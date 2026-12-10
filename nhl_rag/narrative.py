"""Turn a game's raw play-by-play JSON into a readable narrative document.

Rendering is deterministic: the same JSON (and standings) always produce the
same text, so the text's hash only changes when the underlying data does.
Bump RENDERER_VERSION whenever the output format changes; the pipeline then
re-renders every document.
"""

import hashlib
import re
from datetime import date

# Stored on every document; a document with an older version gets re-rendered.
RENDERER_VERSION = "v2"  # v2: shootout sections no longer say "No goals or penalties" above the goal

# The API's penalty codes (descKey) mapped to readable names. Codes not
# listed here fall back to the code with dashes turned into spaces.
PENALTY_NAMES = {
    "hooking": "hooking", "tripping": "tripping", "slashing": "slashing",
    "high-sticking": "high-sticking", "interference": "interference",
    "roughing": "roughing", "holding": "holding", "cross-checking": "cross-checking",
    "delaying-game-puck-over-glass": "delay of game (puck over glass)",
    "too-many-men-on-the-ice": "too many men on the ice", "fighting": "fighting",
}


def content_hash(text: str) -> str:
    """SHA-256 of the text. Same text, same hash, so a changed hash means changed text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _name(d: dict | None) -> str:
    """The English value of an API name field, e.g. {"default": "Canadiens"} -> "Canadiens"."""
    return (d or {}).get("default", "")


def _period_label(desc: dict) -> str:
    """Human-readable section title for a period: "Period 2", "Overtime" or "Shootout"."""
    kind = desc.get("periodType", "REG")
    if kind == "OT":
        return "Overtime"
    if kind == "SO":
        return "Shootout"
    return f"Period {desc.get('number')}"


def _section_key(desc: dict) -> str:
    """Machine key for a period, used in chunk IDs: "period_2", "overtime" or "shootout"."""
    kind = desc.get("periodType", "REG")
    return {"OT": "overtime", "SO": "shootout"}.get(kind, f"period_{desc.get('number')}")


def _full_name(team: dict) -> str:
    """City and team name from the API, e.g. "Montréal Canadiens"."""
    return f"{_name(team.get('placeName'))} {_name(team.get('commonName'))}".strip()


def _team_line(team: dict, standing: dict | None) -> str:
    """"Montréal Canadiens (MTL)", followed by the team's record if standings are available."""
    line = f"{_full_name(team)} ({team['abbrev']})"
    if standing:
        line += (
            f": {standing['record']}, {standing['points']} pts, "
            f"#{standing['division_rank']} in the {standing['division_name']}, "
            f"last 10 {standing['last_10_record']}, streak {standing['streak']}"
        )
    return line


def render(pbp: dict, standings: dict[str, dict] | None = None) -> tuple[str, list[dict]]:
    """Return (full text, sections).

    standings maps team abbreviation -> that team's standings row entering the
    game (from the warehouse); pass None to leave records out.
    Each section is {"key", "title", "lines"}; the chunker uses them.
    """
    # ---- Lookups: team ID -> abbreviation, player ID -> full name ----
    standings = standings or {}
    away, home = pbp["awayTeam"], pbp["homeTeam"]
    teams_by_id = {away["id"]: away["abbrev"], home["id"]: home["abbrev"]}
    players = {
        p["playerId"]: f"{_name(p.get('firstName'))} {_name(p.get('lastName'))}".strip()
        for p in pbp.get("rosterSpots", [])
    }

    def who(pid) -> str:
        """A player's name from their ID."""
        return players.get(pid, "unknown player")

    # Group events by period, in order.
    periods: list[tuple[dict, list[dict]]] = []
    for play in pbp.get("plays", []):
        desc = play.get("periodDescriptor", {})
        if not periods or periods[-1][0].get("number") != desc.get("number"):
            periods.append((desc, []))
        periods[-1][1].append(play)

    # ---- Final result: who won, and whether it was in regulation, OT or a shootout ----
    last_type = (pbp.get("gameOutcome") or {}).get("lastPeriodType", "REG")
    ending = {"REG": "in regulation", "OT": "in overtime", "SO": "in a shootout"}.get(last_type, "")
    away_score, home_score = away.get("score", 0), home.get("score", 0)
    winner = away if away_score > home_score else home
    loser = home if winner is away else away

    # ---- One section per period: goals and penalties in order, then shots ----
    total_shots = {away["abbrev"]: 0, home["abbrev"]: 0}
    total_pim = {away["abbrev"]: 0, home["abbrev"]: 0}
    sections = []

    for desc, plays in periods:
        lines = []
        shots = {away["abbrev"]: 0, home["abbrev"]: 0}
        for play in plays:
            kind = play.get("typeDescKey")
            det = play.get("details", {})
            team = teams_by_id.get(det.get("eventOwnerTeamId"), "")
            t = play.get("timeInPeriod", "")
            # Count shots (a goal is also a shot on goal). Shootout attempts don't count.
            if kind in ("shot-on-goal", "goal") and team and desc.get("periodType") != "SO":
                shots[team] += 1
            # Goal line: time, team, scorer, shot type, assists, running score.
            if kind == "goal":
                assists = [who(det[a]) for a in ("assist1PlayerId", "assist2PlayerId") if det.get(a)]
                line = f"{t} GOAL {team}: {who(det.get('scoringPlayerId'))}"
                if det.get("shotType"):
                    line += f" ({det['shotType']} shot)"
                line += f", assisted by {' and '.join(assists)}" if assists else ", unassisted"
                if desc.get("periodType") != "SO":
                    line += f". Score: {away['abbrev']} {det.get('awayScore', 0)}, {home['abbrev']} {det.get('homeScore', 0)}."
                lines.append(line)
            # Penalty line: time, team, player, infraction, minutes, who drew it.
            elif kind == "penalty":
                minutes = det.get("duration", 0)
                if team:
                    total_pim[team] += minutes
                infraction = PENALTY_NAMES.get(det.get("descKey", ""), det.get("descKey", "penalty").replace("-", " "))
                line = f"{t} PENALTY {team}: {who(det.get('committedByPlayerId'))}, {infraction}, {minutes} min"
                if det.get("drawnByPlayerId"):
                    line += f", drawn by {who(det['drawnByPlayerId'])}"
                lines.append(line + ".")
        for abbrev, n in shots.items():
            total_shots[abbrev] += n
        # No goals or penalties this period: say so, so the period still has content.
        # (Checked before the shots line, which shootouts don't get.)
        if not lines:
            lines.append("No goals or penalties.")
        if desc.get("periodType") != "SO":
            lines.append(f"Shots on goal: {away['abbrev']} {shots[away['abbrev']]}, {home['abbrev']} {shots[home['abbrev']]}.")
        sections.append({"key": _section_key(desc), "title": _period_label(desc), "lines": lines})

    # ---- Summary section (first): matchup and records, venue, final score, totals ----
    summary = [
        f"{_team_line(away, standings.get(away['abbrev']))} at {_team_line(home, standings.get(home['abbrev']))}.",
        f"Game {pbp['id']}, played {pbp['gameDate']} at {_name(pbp.get('venue'))}.",
        f"Final score: {away['abbrev']} {away_score}, {home['abbrev']} {home_score}. "
        f"{_name(winner.get('commonName'))} beat the {_name(loser.get('commonName'))} {ending}.".replace("  ", " "),
        f"Total shots on goal: {away['abbrev']} {total_shots[away['abbrev']]}, {home['abbrev']} {total_shots[home['abbrev']]}. "
        f"Penalty minutes: {away['abbrev']} {total_pim[away['abbrev']]}, {home['abbrev']} {total_pim[home['abbrev']]}.",
    ]
    if standings:
        summary.insert(1, "Records shown are entering the game.")
    sections.insert(0, {"key": "summary", "title": "Summary", "lines": summary})

    # ---- Full text: sections separated by a blank line, each starting with its title ----
    text = "\n\n".join(s["title"] + "\n" + "\n".join(s["lines"]) for s in sections)
    return text, sections


def title(pbp: dict) -> str:
    """The context header repeated on every chunk of this game, built from raw JSON.

    e.g. "Vegas Golden Knights (VGK) at Montréal Canadiens (MTL), December 8, 2026 (2026-12-08)"
    """
    away, home = pbp["awayTeam"], pbp["homeTeam"]
    return context_title(away["abbrev"], home["abbrev"], pbp["gameDate"], _full_name(away), _full_name(home))


def context_title(away: str, home: str, game_date, away_name: str = "", home_name: str = "") -> str:
    """The same header as title(), built from a stored document's columns.

    Full team names and the written-out date are there because people ask
    about "the Canadiens on December 8", not "MTL on 2026-12-08"; the
    abbreviations and ISO date stay so searches using those still match.
    A missing full name falls back to the abbreviation alone.
    """
    d = date.fromisoformat(str(game_date))
    away_part = f"{away_name} ({away})" if away_name else away
    home_part = f"{home_name} ({home})" if home_name else home
    return f"{away_part} at {home_part}, {d:%B} {d.day}, {d.year} ({d.isoformat()})"


def team_names_from_text(text: str, away: str, home: str) -> tuple[str, str]:
    """Full team names read back from a stored document's matchup line
    (the first line of the summary, written by render), e.g.
    "Ottawa Senators (OTT) at Montréal Canadiens (MTL)." -> ("Ottawa Senators", "Montréal Canadiens").
    A name that can't be found comes back as "" (context_title then uses the abbreviation).
    """
    lines = text.split("\n")
    matchup = lines[1] if len(lines) > 1 else ""
    away_match = re.match(rf"(.+?) \({re.escape(away)}\)", matchup)
    home_match = re.search(rf" at (.+?) \({re.escape(home)}\)", matchup)
    return (away_match.group(1) if away_match else "", home_match.group(1) if home_match else "")


def sections_from_text(text: str) -> list[dict]:
    """Rebuild sections from a stored document's text (the inverse of render's
    join), so chunking runs from the vector store without re-reading the lake."""
    sections = []
    for block in text.split("\n\n"):
        heading, *lines = block.split("\n")
        if heading == "Summary":
            key = "summary"
        elif heading == "Overtime":
            key = "overtime"
        elif heading == "Shootout":
            key = "shootout"
        else:
            key = "period_" + heading.removeprefix("Period ").strip()
        sections.append({"key": key, "title": heading, "lines": lines})
    return sections
