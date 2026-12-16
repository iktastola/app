from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends

from config import db
from deps import get_current_user
from models import ClubBestsRequest, ClubBestsResponse, User
from services import CLUB_BEST_CATEGORY_ORDER, get_club_best_category

router = APIRouter()

STYLE_ORDER = ["Libre", "Espalda", "Braza", "Mariposa", "Estilos"]


def _parse_datetime(value) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


@router.post("/club-bests", response_model=ClubBestsResponse)
async def club_bests(request: ClubBestsRequest, current_user: User = Depends(get_current_user)):
    swimmers = await db.users.find(
        {"role": "swimmer"},
        {"_id": 0, "id": 1, "name": 1, "birth_date": 1, "gender": 1},
    ).to_list(1000)
    swimmers_by_id = {swimmer["id"]: swimmer for swimmer in swimmers if swimmer.get("id")}

    times = await db.swim_times.find(
        {"oficial": True, "time_seconds": {"$gt": 0}},
        {"_id": 0},
    ).to_list(10000)

    bests = {}

    for time in times:
        swimmer = swimmers_by_id.get(time.get("swimmer_id"))
        if not swimmer:
            continue

        birth_date = _parse_datetime(swimmer.get("birth_date"))
        mark_date = _parse_datetime(time.get("date"))
        if birth_date is None or mark_date is None:
            continue

        distance = int(time.get("distance") or 0)
        style = time.get("style")
        if not distance or not style:
            continue

        category = get_club_best_category(birth_date, mark_date)
        gender = swimmer.get("gender")
        gender = "mas" if gender == "mas" else "fem"
        pool = int(time.get("piscina_metros") or 25)
        seconds = float(time["time_seconds"])

        key = (gender, category, pool, distance, style)
        row = {
            "id": time.get("id"),
            "swimmer_id": swimmer["id"],
            "swimmer_name": swimmer.get("name", ""),
            "distance": distance,
            "style": style,
            "time_seconds": seconds,
            "date": time.get("date"),
            "competition": time.get("competition"),
            "pool": pool,
            "category": category,
            "gender": gender,
        }

        existing = bests.get(key)
        if existing is None or seconds < existing["time_seconds"]:
            bests[key] = row

    def matches(row):
        if row["gender"] != request.gender:
            return False
        if request.pool is not None and row["pool"] != request.pool:
            return False
        if request.style and row["style"] != request.style:
            return False
        return True

    matching_rows = [row for row in bests.values() if matches(row)]
    categories = sorted(
        {row["category"] for row in matching_rows},
        key=lambda category: (
            CLUB_BEST_CATEGORY_ORDER.index(category)
            if category in CLUB_BEST_CATEGORY_ORDER
            else len(CLUB_BEST_CATEGORY_ORDER)
        ),
    )

    if request.category:
        matching_rows = [row for row in matching_rows if row["category"] == request.category]

    matching_rows.sort(
        key=lambda row: (
            STYLE_ORDER.index(row["style"]) if row["style"] in STYLE_ORDER else len(STYLE_ORDER),
            row["distance"],
            row["time_seconds"],
        )
    )

    return {"rows": matching_rows, "categories": categories}
