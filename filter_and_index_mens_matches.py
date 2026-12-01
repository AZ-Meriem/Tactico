"""
Spatio-Temporal Tactical Analytics Pipeline: Population Filtering & Indexing
Filters StatsBomb Open Data repository to retain exclusively elite men's professional matches
(competition_gender == 'male'), generates the master match metadata index (mens_matches_index.csv),
and prunes all non-men's JSON event and freeze-frame tracking files.
"""

import os
import json
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "open-data", "data")
COMPETITIONS_PATH = os.path.join(DATA_DIR, "competitions.json")
MATCHES_DIR = os.path.join(DATA_DIR, "matches")
EVENTS_DIR = os.path.join(DATA_DIR, "events")
THREESIXTY_DIR = os.path.join(DATA_DIR, "three-sixty")
OUTPUT_CSV_PATH = os.path.join(BASE_DIR, "mens_matches_index.csv")

def filter_and_index_mens_matches():
    logging.info("Reading competitions metadata from: %s", COMPETITIONS_PATH)
    if not os.path.exists(COMPETITIONS_PATH):
        raise FileNotFoundError(f"Competitions file not found at {COMPETITIONS_PATH}")

    with open(COMPETITIONS_PATH, "r", encoding="utf-8") as f:
        competitions = json.load(f)

    # Filter for male competitions strictly
    male_competitions = [c for c in competitions if c.get("competition_gender") == "male"]
    logging.info("Identified %d male competitions / season pairs out of %d total competitions.",
                 len(male_competitions), len(competitions))

    mens_matches_records = []
    male_match_ids = set()

    for comp in male_competitions:
        comp_id = comp["competition_id"]
        season_id = comp["season_id"]
        comp_name = comp.get("competition_name", "")
        season_name = comp.get("season_name", "")
        country_name = comp.get("country_name", "")

        match_file_path = os.path.join(MATCHES_DIR, str(comp_id), f"{season_id}.json")
        if not os.path.exists(match_file_path):
            logging.warning("Match file does not exist: %s", match_file_path)
            continue

        with open(match_file_path, "r", encoding="utf-8") as mf:
            matches = json.load(mf)

        for m in matches:
            m_id = m.get("match_id")
            if not m_id:
                continue

            male_match_ids.add(m_id)

            home_team = m.get("home_team", {})
            away_team = m.get("away_team", {})
            comp_stage = m.get("competition_stage")
            stadium = m.get("stadium")
            referee = m.get("referee")

            record = {
                "match_id": m_id,
                "match_date": m.get("match_date"),
                "kick_off": m.get("kick_off"),
                "competition_id": comp_id,
                "competition_name": comp_name,
                "country_name": country_name,
                "season_id": season_id,
                "season_name": season_name,
                "home_team_id": home_team.get("home_team_id"),
                "home_team_name": home_team.get("home_team_name"),
                "home_team_gender": home_team.get("home_team_gender"),
                "away_team_id": away_team.get("away_team_id"),
                "away_team_name": away_team.get("away_team_name"),
                "away_team_gender": away_team.get("away_team_gender"),
                "home_score": m.get("home_score"),
                "away_score": m.get("away_score"),
                "match_status": m.get("match_status"),
                "match_status_360": m.get("match_status_360"),
                "match_week": m.get("match_week"),
                "competition_stage": comp_stage.get("name") if isinstance(comp_stage, dict) else comp_stage,
                "stadium_name": stadium.get("name") if isinstance(stadium, dict) else None,
                "referee_name": referee.get("name") if isinstance(referee, dict) else None,
                "last_updated": m.get("last_updated"),
                "last_updated_360": m.get("last_updated_360")
            }
            mens_matches_records.append(record)

    df_mens = pd.DataFrame(mens_matches_records)
    # Deduplicate in case a match appears multiple times
    df_mens.drop_duplicates(subset=["match_id"], inplace=True)
    df_mens.sort_values(by=["competition_name", "season_name", "match_date", "match_id"], inplace=True)

    # Flag availability of events and 360 files
    existing_events = {int(os.path.splitext(f)[0]) for f in os.listdir(EVENTS_DIR) if f.endswith(".json")}
    existing_360 = {int(os.path.splitext(f)[0]) for f in os.listdir(THREESIXTY_DIR) if f.endswith(".json")} if os.path.exists(THREESIXTY_DIR) else set()

    df_mens["has_events"] = df_mens["match_id"].isin(existing_events)
    df_mens["has_360"] = df_mens["match_id"].isin(existing_360)

    # Save to mens_matches_index.csv
    df_mens.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8")
    logging.info("Saved %d men's matches to index: %s", len(df_mens), OUTPUT_CSV_PATH)
    logging.info("Men's matches with standard event files: %d", df_mens["has_events"].sum())
    logging.info("Men's matches with 360 freeze-frame files: %d", df_mens["has_360"].sum())

    # Prune non-men's files from events directory
    deleted_events_count = 0
    if os.path.exists(EVENTS_DIR):
        for fname in os.listdir(EVENTS_DIR):
            if fname.endswith(".json"):
                try:
                    mid = int(os.path.splitext(fname)[0])
                    if mid not in male_match_ids:
                        os.remove(os.path.join(EVENTS_DIR, fname))
                        deleted_events_count += 1
                except ValueError:
                    continue
        logging.info("Deleted %d non-men's event JSON files from %s", deleted_events_count, EVENTS_DIR)
        remaining_events = len([f for f in os.listdir(EVENTS_DIR) if f.endswith(".json")])
        logging.info("Remaining event JSON files: %d", remaining_events)

    # Prune non-men's files from three-sixty directory
    deleted_360_count = 0
    if os.path.exists(THREESIXTY_DIR):
        for fname in os.listdir(THREESIXTY_DIR):
            if fname.endswith(".json"):
                try:
                    mid = int(os.path.splitext(fname)[0])
                    if mid not in male_match_ids:
                        os.remove(os.path.join(THREESIXTY_DIR, fname))
                        deleted_360_count += 1
                except ValueError:
                    continue
        logging.info("Deleted %d non-men's 360 JSON files from %s", deleted_360_count, THREESIXTY_DIR)
        remaining_360 = len([f for f in os.listdir(THREESIXTY_DIR) if f.endswith(".json")])
        logging.info("Remaining 360 JSON files: %d", remaining_360)

    print("\n" + "="*60)
    print("POPULATION FILTERING & DATASET PRUNING SUMMARY:")
    print("="*60)
    print(f"Total Men's Competitions/Seasons: {len(male_competitions)}")
    print(f"Total Men's Matches Indexed:      {len(df_mens)}")
    print(f"Men's Matches with Event Data:    {df_mens['has_events'].sum()}")
    print(f"Men's Matches with 360 Data:      {df_mens['has_360'].sum()}")
    print(f"Master Index File Created:        {OUTPUT_CSV_PATH}")
    print(f"Non-Men's Event Files Removed:    {deleted_events_count}")
    print(f"Non-Men's 360 Files Removed:      {deleted_360_count}")
    print(f"Retained Event Files on Disk:     {len([f for f in os.listdir(EVENTS_DIR) if f.endswith('.json')])}")
    print(f"Retained 360 Files on Disk:       {len([f for f in os.listdir(THREESIXTY_DIR) if f.endswith('.json')])}")
    print("="*60 + "\n")

if __name__ == "__main__":
    filter_and_index_mens_matches()

