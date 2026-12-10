"""Read-only access to the shared ClickHouse warehouse built by nhldata_integrations_datawarehouse."""

import os

import clickhouse_connect


def _client():
    """A ClickHouse HTTP client (defaults to the warehouse repo's local container on localhost:8123)."""
    return clickhouse_connect.get_client(
        host=os.environ.get("CH_HOST", "localhost"),
        port=int(os.environ.get("CH_PORT", "8123")),
        username=os.environ["CH_USER"],
        password=os.environ["CH_PASSWORD"],
    )


def standings_on(dates: list[str]) -> dict[tuple[str, str], dict]:
    """Team standings from marts.fct_standings_daily, keyed by (standings_date, team_abbrev).

    The warehouse pulls standings each morning, so the row for a game's date
    is each team's record going into that game.
    """
    if not dates:
        return {}
    # One query for all the dates at once, rather than one per game.
    result = _client().query(
        """
        select toString(standings_date), team_abbrev, record, points,
               division_name, division_rank, last_10_record, streak
        from marts.fct_standings_daily
        where standings_date in %(dates)s
        """,
        parameters={"dates": sorted(set(dates))},
    )
    # Turn the rows into a lookup: (date, team) -> that team's standings.
    return {
        (row[0], row[1]): {
            "record": row[2],
            "points": row[3],
            "division_name": row[4],
            "division_rank": row[5],
            "last_10_record": row[6],
            "streak": row[7],
        }
        for row in result.result_rows
    }
