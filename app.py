import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from feature_utils import FEATURE_COLUMNS, extract_audio_features

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(__file__)
METADATA_PATH = os.path.join(BASE_DIR, 'fma_metadata', 'tracks.csv')
AUDIO_FEATURES_PATH = os.path.join(BASE_DIR, 'audio_features.csv')
AUDIO_DIR = os.path.join(BASE_DIR, 'fma_small')
INGEST_DIR = os.path.join(BASE_DIR, 'ingested_audio')
INGEST_CSV_PATH = os.path.join(BASE_DIR, 'ingested_tracks.csv')
INGEST_ID_START = 900000


@st.cache_data
def load_catalog_data():
    audio_df = pd.read_csv(AUDIO_FEATURES_PATH, index_col=0)

    try:
        meta_df = pd.read_csv(METADATA_PATH, index_col=0, header=[0, 1])
    except Exception:
        meta_df = pd.read_csv(METADATA_PATH, index_col=0, header=0)

    def locate_set_column(df):
        candidates = [('set', 'subset'), 'set.subset', 'set_subset', ('set', 'split')]
        for c in candidates:
            if c in df.columns:
                return c
        return None

    set_col = locate_set_column(meta_df)
    if set_col is not None:
        small_meta = meta_df[meta_df[set_col] == 'small']
    else:
        small_meta = meta_df

    def find_column(df, patterns):
        normalized_patterns = [p.lower() for p in patterns]
        for col in df.columns:
            if isinstance(col, tuple):
                candidates = [
                    '.'.join(col).lower(),
                    '_'.join(col).lower(),
                    col[-1].lower(),
                    col[0].lower()
                ]
            else:
                candidates = [str(col).lower()]

            for pattern in normalized_patterns:
                if pattern in candidates:
                    return col
        return None

    title_key = find_column(small_meta, ['track.title', 'title', 'track_title'])
    artist_key = find_column(small_meta, ['track.artist_name', 'artist_name', 'artist'])
    genre_key = find_column(small_meta, ['track.genre_top', 'genre_top', 'genre'])

    if not (title_key and artist_key and genre_key):
        raise KeyError('Could not locate required metadata columns (title/artist/genre) in tracks.csv')

    tracks_info = pd.DataFrame(index=small_meta.index)
    tracks_info['title'] = small_meta[title_key]
    tracks_info['artist'] = small_meta[artist_key]
    tracks_info['genre'] = small_meta[genre_key]
    tracks_info = tracks_info.dropna(subset=['title', 'artist', 'genre'])

    for col in ['title', 'artist', 'genre']:
        tracks_info[col] = tracks_info[col].astype(str).str.strip()
        tracks_info = tracks_info[tracks_info[col] != '']
        tracks_info = tracks_info[tracks_info[col].str.lower() != 'nan']

    final_df = audio_df.join(tracks_info, how='inner')
    final_df['source'] = 'catalog'
    final_df['audio_file'] = ''

    for col in FEATURE_COLUMNS:
        if col not in final_df.columns:
            final_df[col] = 0.0

    return final_df[FEATURE_COLUMNS + ['title', 'artist', 'genre', 'source', 'audio_file']]


def load_persisted_ingested_data():
    if not os.path.exists(INGEST_CSV_PATH):
        cols = FEATURE_COLUMNS + ['title', 'artist', 'genre', 'source', 'audio_file']
        return pd.DataFrame(columns=cols)

    df = pd.read_csv(INGEST_CSV_PATH, index_col=0)

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0

    for col in ['title', 'artist', 'genre', 'source', 'audio_file']:
        if col not in df.columns:
            df[col] = ''

    df['source'] = df['source'].replace('', 'ingested')
    return df[FEATURE_COLUMNS + ['title', 'artist', 'genre', 'source', 'audio_file']]


def build_working_dataset():
    catalog_df = load_catalog_data()
    persisted_df = load_persisted_ingested_data()
    session_df = st.session_state.get('session_ingested_df', pd.DataFrame())

    frames = [catalog_df]
    if not persisted_df.empty:
        frames.append(persisted_df)
    if not session_df.empty:
        frames.append(session_df)

    combined = pd.concat(frames, axis=0, join='outer')
    combined = combined[~combined.index.duplicated(keep='last')]
    combined[FEATURE_COLUMNS] = combined[FEATURE_COLUMNS].apply(pd.to_numeric, errors='coerce').fillna(0.0)

    for col in ['title', 'artist', 'genre', 'source', 'audio_file']:
        combined[col] = combined[col].fillna('').astype(str)

    return combined[FEATURE_COLUMNS + ['title', 'artist', 'genre', 'source', 'audio_file']]


def get_catalog_audio_path(track_id):
    id_str = '{:06d}'.format(int(track_id))
    folder = id_str[:3]
    path = os.path.join(AUDIO_DIR, folder, id_str + '.mp3')
    return path if os.path.exists(path) else None


def get_ingested_audio_path(audio_file_name):
    if not audio_file_name:
        return None
    path = os.path.join(INGEST_DIR, audio_file_name)
    return path if os.path.exists(path) else None


def render_audio(track_id, row):
    session_audio = st.session_state.get('session_audio_bytes', {})
    if int(track_id) in session_audio:
        st.audio(session_audio[int(track_id)])
        return

    if row.get('source', 'catalog') == 'catalog':
        path = get_catalog_audio_path(track_id)
    else:
        path = get_ingested_audio_path(row.get('audio_file', ''))

    if path:
        st.audio(path)
    else:
        st.write('Audio missing')


def next_ingested_track_id(existing_index):
    numeric_ids = []
    for idx in existing_index:
        try:
            numeric_ids.append(int(idx))
        except Exception:
            continue

    if not numeric_ids:
        return INGEST_ID_START
    return max(INGEST_ID_START, max(numeric_ids) + 1)


def recommend_for_target(df, target_id, weight=0.5, top_k=5):
    scaler = MinMaxScaler()
    scaled_audio = scaler.fit_transform(df[FEATURE_COLUMNS])

    target_pos = df.index.get_loc(target_id)
    target_audio = scaled_audio[target_pos].reshape(1, -1)
    audio_scores = cosine_similarity(scaled_audio, target_audio).ravel()

    target_genre = str(df.iloc[target_pos]['genre'])
    meta_scores = (df['genre'].astype(str) == target_genre).astype(float).to_numpy()

    hybrid_scores = (audio_scores * weight) + (meta_scores * (1 - weight))
    hybrid_scores[target_pos] = float('-inf')
    top_positions = hybrid_scores.argsort()[::-1][:top_k]

    return df.iloc[top_positions], hybrid_scores


def build_track_label(df, track_id):
    row = df.loc[track_id]
    return f"{row['title']} - {row['artist']} [{track_id}]"


def persist_ingested_track(track_id, row_dict, uploaded_file):
    os.makedirs(INGEST_DIR, exist_ok=True)

    ext = Path(uploaded_file.name).suffix.lower() or '.mp3'
    saved_name = f'{track_id}{ext}'
    saved_path = os.path.join(INGEST_DIR, saved_name)

    with open(saved_path, 'wb') as out_file:
        out_file.write(uploaded_file.getbuffer())

    record = row_dict.copy()
    record['source'] = 'ingested'
    record['audio_file'] = saved_name

    add_df = pd.DataFrame([record], index=[track_id])

    if os.path.exists(INGEST_CSV_PATH):
        current = pd.read_csv(INGEST_CSV_PATH, index_col=0)
        merged = pd.concat([current, add_df], axis=0)
        merged = merged[~merged.index.duplicated(keep='last')]
    else:
        merged = add_df

    merged.to_csv(INGEST_CSV_PATH)


def add_session_ingested_track(track_id, row_dict, uploaded_file):
    row = row_dict.copy()
    row['source'] = 'session'
    row['audio_file'] = ''

    add_df = pd.DataFrame([row], index=[track_id])

    if 'session_ingested_df' not in st.session_state:
        st.session_state['session_ingested_df'] = add_df
    else:
        st.session_state['session_ingested_df'] = pd.concat([st.session_state['session_ingested_df'], add_df], axis=0)
        st.session_state['session_ingested_df'] = st.session_state['session_ingested_df'][
            ~st.session_state['session_ingested_df'].index.duplicated(keep='last')
        ]

    if 'session_audio_bytes' not in st.session_state:
        st.session_state['session_audio_bytes'] = {}
    st.session_state['session_audio_bytes'][int(track_id)] = uploaded_file.getvalue()


def main():
    st.set_page_config(page_title='Hybrid Music Recommender', layout='wide')
    st.title('Hybrid Content-Based Music Recommender')
    st.markdown(
        'Combine **audio similarity** (MFCC + spectral features) with **genre metadata**. '
        'Use the second tab to ingest your own songs.'
    )

    with st.spinner('Loading database...'):
        df = build_working_dataset()

    tab_recommend, tab_ingest = st.tabs(['Recommend', 'Ingest Song'])

    with tab_recommend:
        st.sidebar.header('Settings')
        weight = st.sidebar.slider('Hybrid Weight (Audio vs Metadata)', 0.0, 1.0, 0.5)
        st.sidebar.caption('0.0 = genre-only | 1.0 = audio-only')

        if df.empty:
            st.error('No tracks are available for recommendation.')
            return

        selected_id = st.selectbox(
            'Select a Song',
            options=df.index.tolist(),
            format_func=lambda tid: build_track_label(df, tid)
        )

        recommendations, hybrid_scores = recommend_for_target(df, selected_id, weight=weight, top_k=5)

        st.subheader('You Selected')
        selected_row = df.loc[selected_id]
        col1, col2 = st.columns([1, 3])
        with col1:
            st.metric(label='Genre', value=selected_row['genre'])
            st.caption(f"Source: {selected_row.get('source', 'catalog')}")
        with col2:
            render_audio(selected_id, selected_row)

        st.divider()
        st.subheader('Top 5 Recommendations')

        for rank, (track_id, row) in enumerate(recommendations.iterrows(), start=1):
            with st.container():
                col_a, col_b, col_c = st.columns([2, 1, 2])
                with col_a:
                    st.markdown(f"**{rank}. {row['title']}**")
                    st.caption(f"Artist: {row['artist']}")
                with col_b:
                    st.markdown(f"*{row['genre']}*")
                    score = float(hybrid_scores[df.index.get_loc(track_id)])
                    st.progress(min(max(score, 0.0), 1.0))
                    st.caption(f'Score: {score:.3f}')
                with col_c:
                    render_audio(track_id, row)
                st.markdown('---')

    with tab_ingest:
        st.subheader('Ingest a New Song')
        st.write('Upload a local audio file and add metadata to include it in recommendations.')

        upload = st.file_uploader('Audio file', type=['mp3', 'wav', 'flac', 'ogg', 'm4a'])
        title = st.text_input('Song title')
        artist = st.text_input('Artist')

        existing_genres = sorted(df['genre'].dropna().astype(str).unique().tolist())
        mode = st.radio('Genre input mode', ['Select existing', 'Type new'], horizontal=True)

        if mode == 'Select existing':
            genre = st.selectbox('Genre', existing_genres if existing_genres else ['Unknown'])
        else:
            genre = st.text_input('Genre', value='Unknown')

        persist = st.checkbox('Persist to local ingestion catalog', value=True)

        if st.button('Ingest Song', type='primary'):
            if upload is None:
                st.error('Please upload an audio file.')
                return
            if not title.strip() or not artist.strip() or not genre.strip():
                st.error('Title, artist, and genre are required.')
                return

            track_id = next_ingested_track_id(df.index)
            suffix = Path(upload.name).suffix or '.mp3'
            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(upload.getbuffer())
                    temp_path = tmp.name

                feature_values = extract_audio_features(temp_path, duration=30)

                row_dict = {
                    'title': title.strip(),
                    'artist': artist.strip(),
                    'genre': genre.strip()
                }
                for idx, col in enumerate(FEATURE_COLUMNS):
                    row_dict[col] = float(feature_values[idx])

                if persist:
                    persist_ingested_track(track_id, row_dict, upload)

                add_session_ingested_track(track_id, row_dict, upload)
                st.success(f'Song ingested with track_id={track_id}. It is now available in recommendations.')
                st.cache_data.clear()
            except Exception as exc:
                st.error(f'Failed to ingest song: {exc}')
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


if __name__ == '__main__':
    main()
