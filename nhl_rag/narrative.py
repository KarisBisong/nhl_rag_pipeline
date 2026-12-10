"""Turn a game's raw play-by-play JSON into a readable narrative document.

Rendering is deterministic: the same JSON (and standings) always produce the
same text, so the text's hash only changes when the underlying data does.
Bump RENDERER_VERSION whenever the output format changes; the pipeline then
re-renders every document.
"""

import hashlib

RENDERER_VERSION = "v1"

PENALTY_NAMES = {
    "hooking": "hooking", "tripping": "tripping", "slashing": "slashing",
    "high-sticking": "high-sticking", "interference": "interference",
    "roughing": "roughing", "holding": "holding", "cross-checking": "cross-checking",
    "delaying-game-puck-over-glass": "delay of game (puck over glass)",
    "too-many-men-on-the-ice": "too many men on the ice", "fighting": "fighting",
}


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _name(d: dict | None) -> str:
    return (d or {}).get("default", "")


def _period_label(desc: dict) -> str:
    kind = desc.get("periodType", "REG")
    if kind == "OT":
        return "Overtime"
    if kind == "SO":
        return "Shootout"
    return f"Period {desc.get('number')}"


def _section_key(desc: dict) -> str:
    kind = desc.get("periodType", "REG")
    return {"OT": "overtime", "SO": "shootout"}.get(kind, f"period_{desc.get('number')}")


def _team_line(team: dict, standing: dict | None) -> str:
    full = f"{_name(team.get('placeName'))} {_name(team.get('commonName'))}".strip()
    line = f"{full} ({team['abbrev']})"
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
    standings = standings or {}
    away, home = pbp["awayTeam"], pbp["homeTeam"]
    teams_by_id = {away["id"]: away["abbrev"], home["id"]: home["abbrev"]}
    players = {
        p["playerId"]: f"{_name(p.get('firstName'))} {_name(p.get('lastName'))}".strip()
        for p in pbp.get("rosterSpots", [])
    }

    def who(pid) -> str:
        return players.get(pid, "unknown player")

    # Group events by period, in order.
    periods: list[tuple[dict, list[dict]]] = []
    for play in pbp.get("plays", []):
        desc = play.get("periodDescriptor", {})
        if not periods or periods[-1][0].get("number") != desc.get("number"):
            periods.append((desc, []))
        periods[-1][1].append(play)

    last_type = (pbp.get("gameOutcome") or {}).get("lastPeriodType", "REG")
    ending = {"REG": "in regulation", "OT": "in overtime", "SO": "in a shootout"}.get(last_type, "")
    away_score, home_score = away.get("score", 0), home.get("score", 0)
    winner = away if away_score > home_score else home
    loser = home if winner is away else away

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
            if kind in ("shot-on-goal", "goal") and team and desc.get("periodType") != "SO":
                shots[team] += 1
            if kind == "goal":
                assists = [who(det[a]) for a in ("assist1PlayerId", "assist2PlayerId") if det.get(a)]
                line = f"{t} GOAL {team}: {who(det.get('scoringPlayerId'))}"
                if det.get("shotType"):
                    line += f" ({det['shotType']} shot)"
                line += f", assisted by {' and '.join(assists)}" if assists else ", unassisted"
                if desc.get("periodType") != "SO":
                    line += f". Score: {away['abbrev']} {det.get('awayScore', 0)}, {home['abbrev']} {det.get('homeScore', 0)}."
                lines.append(line)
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
        if desc.get("periodType") != "SO":
            lines.append(f"Shots on goal: {away['abbrev']} {shots[away['abbrev']]}, {home['abbrev']} {shots[home['abbrev']]}.")
        if len(lines) == 1:
            lines.insert(0, "No goals or penalties.")
        sections.append({"key": _section_key(desc), "title": _period_label(desc), "lines": lines})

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

    text = "\n\n".join(s["title"] + "\n" + "\n".join(s["lines"]) for s in sections)
    return text, sections


def title(pbp: dict) -> str:
    """Short context header repeated on every chunk, e.g. 'VGK at MTL, 2026-12-08'."""
    return context_title(pbp["awayTeam"]["abbrev"], pbp["homeTeam"]["abbrev"], pbp["gameDate"])


def context_title(away: str, home: str, game_date) -> str:
    return f"{away} at {home}, {game_date}"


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
