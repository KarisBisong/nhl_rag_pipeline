"""Dagster entry point: the assets, checks, jobs and schedule this repo runs.

    dagster dev -m nhl_rag.definitions
"""

import dagster as dg

from nhl_rag.assets import (
    active_index_is_complete,
    build_and_switch_index,
    chunks_are_well_formed,
    game_chunks,
    game_documents,
    game_embeddings,
    play_by_play_raw,
    standings_mart,
)

# Builds documents -> chunks -> embeddings, in dependency order. The upstream
# lake and warehouse assets aren't in the "rag" group, so they never run here.
rag_daily_job = dg.define_asset_job(
    name="rag_daily_job",
    selection=dg.AssetSelection.groups("rag"),
)

# 6:30am Toronto time: 30 minutes after the warehouse repo's 6:00 run has
# landed last night's play-by-play and refreshed the standings.
rag_daily_schedule = dg.ScheduleDefinition(
    job=rag_daily_job,
    cron_schedule="30 6 * * *",
    execution_timezone="America/Toronto",
)


@dg.job(description="Re-embed every chunk with a new model, then switch search to it with no downtime.")
def reindex_job():
    build_and_switch_index()


# Everything Dagster loads from this module.
defs = dg.Definitions(
    assets=[play_by_play_raw, standings_mart, game_documents, game_chunks, game_embeddings],
    asset_checks=[chunks_are_well_formed, active_index_is_complete],
    jobs=[rag_daily_job, reindex_job],
    schedules=[rag_daily_schedule],
)
