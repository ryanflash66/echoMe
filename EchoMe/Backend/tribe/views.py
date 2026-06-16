from django.shortcuts import render
from rest_framework import generics
from rest_framework.response import Response
from .models import Tribe , User
from .serializers import TribeSerializer , UserSerializer
from rest_framework.decorators import api_view, permission_classes
from social_django.utils import load_strategy, load_backend
import requests
from datetime import datetime, timedelta
from .spotify_utils import refresh_spotify_token
import secrets
from django.utils import timezone
from urllib.parse import urlencode
from django.conf import settings

from rest_framework.permissions import IsAuthenticated
from rest_framework_simplejwt.authentication import JWTAuthentication
from .recommender import HybridRecommender

class TribeListCreate(generics.ListCreateAPIView):
    queryset = Tribe.objects.all()
    serializer_class = TribeSerializer
    authentication_classes = [JWTAuthentication]
    permission_classes = [IsAuthenticated]

class TribeDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = Tribe.objects.all()
    serializer_class = TribeSerializer
    authentication_classes = [JWTAuthentication]
    permission_classes = [IsAuthenticated]

class UserDetail(generics.RetrieveAPIView):
    queryset = User.objects.all()
    serializer_class = UserSerializer
    lookup_field = 'username'
    authentication_classes = [JWTAuthentication]
    permission_classes = [IsAuthenticated]

class UserCreate(generics.CreateAPIView):
    queryset = User.objects.all()
    serializer_class = UserSerializer

    def retrieve(self, request, *args, **kwargs):
        try:
            print(f"Attempting to retrieve user with username: {kwargs.get('username')}")
            instance = self.get_object()
            serializer = self.get_serializer(instance)
            print(f"Serialized data: {serializer.data}")
            return Response(serializer.data)
        except Exception as e:
            print(f"Error retrieving user: {str(e)}")
            raise

@api_view(['GET'])
def spotify_login(request):
    try:
        strategy = load_strategy(request)
        backend = load_backend(
            strategy=strategy,
            name='spotify',
            redirect_uri='http://localhost:8000/api/spotify/callback/'
        )
        
        scope = ' '.join([
            'user-read-email',
            'playlist-read-private',
            'playlist-read-collaborative',
            'user-library-read'
        ])
        
        params = {
            'response_type': 'code',
            'client_id': settings.SOCIAL_AUTH_SPOTIFY_KEY,
            'scope': scope,
            'redirect_uri': 'http://localhost:8000/api/spotify/callback/'
        }
        
        auth_url = f'https://accounts.spotify.com/authorize?{urlencode(params)}'
        return Response({'auth_url': auth_url})
        
    except Exception as e:
        print(f"Login initialization failed: {str(e)}")
        return Response({'error': 'Authentication setup failed'}, status=500)

@api_view(['GET'])
def spotify_callback(request):
    state = request.GET.get('state')
    stored_state = request.session.get('spotify_auth_state')
    
    if not state or state != stored_state:
        return Response({'error': 'State verification failed'}, status=400)
    
    # Clear the state after verification
    del request.session['spotify_auth_state']
    
    code = request.GET.get('code')
    if not code:
        return Response({'error': 'Authorization code missing'}, status=400)
    
    try:
        strategy = load_strategy(request)
        backend = load_backend(
            strategy=strategy,
            name='spotify',
            redirect_uri='http://localhost:8000/api/spotify/callback/'
        )
        
        # Complete the OAuth flow
        user = backend.complete(request=request)
        spotify_data = user.social_auth.get(provider='spotify').extra_data
        
        # Update or create user with Spotify tokens
        user_instance, created = User.objects.get_or_create(username=user.username)
        user_instance.spotify_token = spotify_data.get('access_token')
        user_instance.spotify_refresh_token = spotify_data.get('refresh_token')
        user_instance.spotify_token_expires = timezone.now() + timedelta(
            seconds=spotify_data.get('expires_in', 3600)
        )
        user_instance.save()
        
        return Response({
            'status': 'success',
            'message': 'Spotify authentication successful'
        })
        
    except Exception as e:
        print(f"Callback error: {str(e)}")
        return Response({
            'status': 'error',
            'message': str(e)
        }, status=400)

@api_view(['GET'])
def get_user_playlists(request, username):
    try:
        user = User.objects.get(username=username)
        if not refresh_spotify_token(user):
            return Response({'error': 'Failed to refresh token'}, status=401)

        # Reload user to ensure fresh data
        user.refresh_from_db()

        headers = {'Authorization': f'Bearer {user.spotify_token}'}
        response = requests.get('https://api.spotify.com/v1/me/playlists', headers=headers)
        response.raise_for_status()  # Check for HTTP errors

        return Response(response.json())
    except User.DoesNotExist:
        return Response({'error': 'User not found'}, status=404)
    except requests.HTTPError as e:
        return Response({'error': f'Spotify API error: {str(e)}'}, status=e.response.status_code)


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def get_recommendations(request, username):
    """
    GET /api/users/<username>/recommendations/?k=10

    Returns content-based song recommendations derived from the user's recent
    Spotify listening history fused against songs in their playlists.

    Query parameters
    ----------------
    k : int, default 10
        Number of recommendations to return.
    """
    try:
        user = User.objects.get(username=username)
    except User.DoesNotExist:
        return Response({'error': 'User not found'}, status=404)

    if request.user.username != username:
        return Response({'error': 'Forbidden'}, status=403)

    if not user.spotify_token:
        return Response({'error': 'No Spotify token; connect Spotify first'}, status=400)

    if not refresh_spotify_token(user):
        return Response({'error': 'Failed to refresh Spotify token'}, status=401)

    user.refresh_from_db()
    headers = {'Authorization': f'Bearer {user.spotify_token}'}

    try:
        k = max(1, min(50, int(request.query_params.get('k', 10))))
    except (TypeError, ValueError):
        k = 10

    # Fetch recent tracks for the user's listening profile
    recent_resp = requests.get(
        'https://api.spotify.com/v1/me/player/recently-played',
        headers=headers,
        params={'limit': 50},
    )
    if recent_resp.status_code != 200:
        return Response({'error': 'Could not fetch listening history from Spotify'}, status=502)

    recent_items = recent_resp.json().get('items', [])
    if len(recent_items) < 2:
        return Response({'error': 'Not enough listening history (need at least 2 tracks)'}, status=400)

    history_ids = [item['track']['id'] for item in recent_items if item.get('track')]

    # Fetch audio features for history tracks (Spotify accepts up to 100 IDs)
    af_resp = requests.get(
        'https://api.spotify.com/v1/audio-features',
        headers=headers,
        params={'ids': ','.join(history_ids[:50])},
    )
    if af_resp.status_code != 200:
        return Response({'error': 'Could not fetch audio features from Spotify'}, status=502)

    history_features = [f for f in af_resp.json().get('audio_features', []) if f]
    if not history_features:
        return Response({'error': 'No audio features available for listening history'}, status=400)

    # Gather candidate tracks from the user's playlists
    pl_resp = requests.get(
        'https://api.spotify.com/v1/me/playlists',
        headers=headers,
        params={'limit': 20},
    )
    if pl_resp.status_code != 200:
        return Response({'error': 'Could not fetch playlists from Spotify'}, status=502)

    seen_ids = set(history_ids)
    candidate_track_ids = []

    for playlist in pl_resp.json().get('items', [])[:5]:
        tracks_resp = requests.get(
            f"https://api.spotify.com/v1/playlists/{playlist['id']}/tracks",
            headers=headers,
            params={'limit': 50, 'fields': 'items(track(id))'},
        )
        if tracks_resp.status_code != 200:
            continue
        for item in tracks_resp.json().get('items', []):
            track = item.get('track') or {}
            tid = track.get('id')
            if tid and tid not in seen_ids and tid not in candidate_track_ids:
                candidate_track_ids.append(tid)

    if not candidate_track_ids:
        return Response({'error': 'No candidate tracks found in playlists'}, status=400)

    # Fetch audio features for candidates (max 100)
    caf_resp = requests.get(
        'https://api.spotify.com/v1/audio-features',
        headers=headers,
        params={'ids': ','.join(candidate_track_ids[:100])},
    )
    if caf_resp.status_code != 200:
        return Response({'error': 'Could not fetch candidate audio features from Spotify'}, status=502)

    candidate_features = [f for f in caf_resp.json().get('audio_features', []) if f]
    if not candidate_features:
        return Response({'error': 'No audio features available for candidates'}, status=400)

    candidate_ids = [f['id'] for f in candidate_features]

    rec = HybridRecommender(cf_weight=0.0)
    ranked = rec.recommend(
        history_features=history_features,
        candidate_features=candidate_features,
        candidate_ids=candidate_ids,
        top_k=k,
    )

    return Response({
        'recommendations': [
            {'track_id': tid, 'score': round(score, 4)}
            for tid, score in ranked
        ],
        'history_size': len(history_features),
        'candidates_evaluated': len(candidate_features),
    })
    