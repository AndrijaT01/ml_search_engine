import requests
from pathlib import Path

# --------------------------------------------------
# Lista pesama koje želimo
# --------------------------------------------------
songs = [
    {"artist": "The Beatles", "title": "Yesterday"},
    {"artist": "The Beatles", "title": "Hey Jude"},
    {"artist": "Queen", "title": "Bohemian Rhapsody"},
    {"artist": "Led Zeppelin", "title": "Stairway to Heaven"},
    {"artist": "Guns N' Roses", "title": "Sweet Child O' Mine"},
    {"artist": "Eagles", "title": "Hotel California"},
    {"artist": "Nirvana", "title": "Smells Like Teen Spirit"},
    {"artist": "Oasis", "title": "Wonderwall"},
    {"artist": "The Rolling Stones", "title": "(I Can't Get No) Satisfaction"},
    {"artist": "Adele", "title": "Hello"}
]

# --------------------------------------------------
# Funkcija za dohvat lyrics
# --------------------------------------------------
def get_lyrics(artist, title):
    url = f"https://api.lyrics.ovh/v1/{artist}/{title}"
    response = requests.get(url)
    if response.status_code == 200:
        return response.json().get("lyrics", "")
    else:
        print(f"Lyrics not found for {title} by {artist}")
        return "Lyrics not found."

# --------------------------------------------------
# Kreiramo data direktorijum ako ne postoji
# --------------------------------------------------
data_dir = Path(__file__).resolve().parent.parent / "data"
data_dir.mkdir(parents=True, exist_ok=True)

lyrics_file = data_dir / "lyrics.txt"
queries_file = data_dir / "lyrics_queries.txt"

# --------------------------------------------------
# Generisanje fajlova
# --------------------------------------------------
with open(lyrics_file, "w", encoding="utf-8") as f_docs, \
     open(queries_file, "w", encoding="utf-8") as f_queries:

    for i, s in enumerate(songs, start=1):
        song_id = f"song{i}"
        lyrics = get_lyrics(s["artist"], s["title"])
        # spojimo sve linije u jednu liniju
        lyrics_single_line = " ".join(lyrics.splitlines())
        # documents.txt format
        f_docs.write(f"{song_id}\t{lyrics_single_line}\n")
        # queries.txt – jednostavno: prve 3 reči iz lyrics
        query_text = " ".join(lyrics_single_line.split()[:3])
        f_queries.write(f"q{i}\t{query_text}\t{song_id}\n")

print(f"Lyrics i queries fajlovi generisani u folderu: {data_dir}")
