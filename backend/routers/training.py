import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional, Dict, Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from config import db
from deps import get_current_user
from models import User

router = APIRouter()


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def require_coach(user: User):
    if user.role not in ("admin", "coach"):
        raise HTTPException(status_code=403, detail="Solo entrenador/admin")


# ---------- Enums ----------
class MesoPhase(str, Enum):
    PRE = "PRE"
    GENERAL = "GENERAL"
    ESPECIFICO = "ESPECIFICO"
    COMPETICION = "COMPETICION"


class MicroType(str, Enum):
    CARGA = "C"
    DESCARGA = "D"


class WeekTag(str, Enum):
    TRABAJO_TECNICO = "TRABAJO_TECNICO"
    VELOCIDAD_REACCION = "VELOCIDAD_REACCION"


class Month(str, Enum):
    SEP = "SEP"
    OCT = "OCT"
    NOV = "NOV"
    DIC = "DIC"
    ENE = "ENE"
    FEB = "FEB"
    MAR = "MAR"
    ABR = "ABR"
    MAY = "MAY"
    JUN = "JUN"
    JUL = "JUL"


class Specialty(str, Enum):
    BRAZA = "braza"
    CROL_SPRINT = "crol_sprint"
    CROL_FONDO_ESPALDA = "crol_fondo_espalda"
    ESPALDA = "espalda"
    COMBI = "combi"
    MARIPOSA = "mariposa"


class WorkoutLevel(str, Enum):
    JUNIOR_ABSOLUTO = "junior/absoluto"
    INFANTIL_JUNIOR = "infantil/junior"
    ALEVIN_INFANTIL = "alevin/infantil"
    ABSOLUTO = "absoluto"
    JUNIOR = "junior"
    INFANTIL = "infantil"


class Stroke(str, Enum):
    CROL = "crol"
    ESPALDA = "espalda"
    BRAZA = "braza"
    MARIPOSA = "mariposa"
    COMBINADO = "combinado"
    VARIADO = "variado"
    SUAVE = "suave"
    PATADAS = "patadas"
    PULL = "pull"


class Zone(str, Enum):
    Z1 = "Z1"
    Z2 = "Z2"
    Z3 = "Z3"
    Z4 = "Z4"
    Z5 = "Z5"
    Z6 = "Z6"


class DistanceM(int, Enum):
    D25 = 25
    D50 = 50
    D75 = 75
    D100 = 100
    D150 = 150
    D200 = 200
    D250 = 250
    D300 = 300
    D400 = 400
    D500 = 500
    D600 = 600
    D750 = 750
    D800 = 800
    D1000 = 1000
    D1200 = 1200
    D1500 = 1500
    D2000 = 2000
    D3000 = 3000
    D4000 = 4000
    D5000 = 5000


class RestS(int, Enum):
    R0 = 0
    R15 = 15
    R20 = 20
    R30 = 30
    R45 = 45
    R60 = 60
    R90 = 90
    R120 = 120
    R180 = 180


class BlockName(str, Enum):
    CALENTAMIENTO = "Calentamiento"
    TECNICA = "Técnica"
    ACTIVACION = "Activación"
    AEROBICO = "Aeróbico"
    AEROBICO_UMBRAL = "Aeróbico-umbral"
    UMBRAL = "Umbral"
    RITMO_DE_PRUEBA = "Ritmo de prueba"
    VELOCIDAD = "Velocidad"
    PRINCIPAL = "Principal"
    POTENCIA = "Potencia"
    VUELTA_A_LA_CALMA = "Vuelta a la calma"


class WorkoutStatus(str, Enum):
    DRAFT = "draft"
    PUBLISHED = "published"


# ---------- Models ----------
class WeekIn(BaseModel):
    week_index: int
    label: str = ""
    month: str = ""
    date_start: Optional[str] = None
    meso_phase: str = "GENERAL"  # PRE|GENERAL|ESPECIFICO|COMPETICION
    meso_type: str = ""
    micro_type: str = "C"  # C|D
    sessions_water: int = 0
    sessions_dry: int = 0
    zones: Dict[str, bool] = Field(default_factory=lambda: {"z1": False,"z2": False,"z3": False,"z4": False,"z5": False,"z6": False})
    tags: List[str] = Field(default_factory=list)  # TRABAJO_TECNICO, VELOCIDAD_REACCION
    competition: Optional[str] = None
    notes: str = ""


class PlanIn(BaseModel):
    name: str
    group: str = "junior/absoluto"
    season: str = ""
    status: str = "draft"
    weeks: List[WeekIn] = Field(default_factory=list)


class PlanPatch(BaseModel):
    name: Optional[str] = None
    group: Optional[str] = None
    season: Optional[str] = None
    status: Optional[str] = None


class SessionItem(BaseModel):
    reps: int = 1
    distance_m: int = 0
    stroke: str = ""
    zone: str = ""
    rest_s: int = 0
    notes: str = ""


class SessionBlock(BaseModel):
    name: str
    items: List[SessionItem] = Field(default_factory=list)


class SessionIn(BaseModel):
    week_index: int
    date: Optional[str] = None
    title: str
    specialty: str = "combi"  # braza|crol_sprint|crol_fondo_espalda|espalda|combi
    level: str = "junior/absoluto"
    objective: str = ""
    volume_m: int = 0
    blocks: List[SessionBlock] = Field(default_factory=list)
    status: str = "draft"


class AssignIn(BaseModel):
    swimmer_ids: List[str]
    date: Optional[str] = None


class TemplateItemIn(BaseModel):
    reps: int = Field(ge=1, le=100)
    distance_m: DistanceM
    stroke: Stroke
    zone: Optional[Zone] = None
    rest_s: RestS = RestS.R0
    notes: str = ""


class TemplateBlockIn(BaseModel):
    name: BlockName
    items: List[TemplateItemIn] = Field(default_factory=list)


class TemplateIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    objective: str = ""
    specialty: Specialty = Specialty.COMBI
    level: WorkoutLevel = WorkoutLevel.JUNIOR_ABSOLUTO
    phase: Optional[MesoPhase] = None
    blocks: List[TemplateBlockIn] = Field(default_factory=list)
    status: WorkoutStatus = WorkoutStatus.DRAFT


class AssociateTemplateIn(BaseModel):
    template_id: str
    date: Optional[str] = None


TEMPLATE_CONTENT_FIELDS = (
    "title", "objective", "specialty", "level", "phase",
    "blocks", "volume_m", "distances",
)


def _template_stats(blocks: List[Dict[str, Any]]):
    distances = set()
    volume = 0
    for b in blocks:
        for it in b.get("items", []):
            d = int(it.get("distance_m") or 0)
            r = int(it.get("reps") or 0)
            if d:
                distances.add(d)
            volume += r * d
    return sorted(distances), volume


def _template_doc_from_in(data: TemplateIn) -> dict:
    doc = data.model_dump(mode="json")
    doc["distances"], doc["volume_m"] = _template_stats(doc["blocks"])
    return doc


def _merge_template_content(session: dict, templates: Dict[str, dict]) -> dict:
    tid = session.get("template_id")
    tpl = templates.get(tid) if tid else None
    if not tpl:
        return session
    return {**session, **{k: tpl[k] for k in TEMPLATE_CONTENT_FIELDS if k in tpl}}


async def _load_templates_for_sessions(sessions: List[dict]) -> Dict[str, dict]:
    tids = list(dict.fromkeys(s.get("template_id") for s in sessions if s.get("template_id")))
    if not tids:
        return {}
    docs = await db.training_templates.find({"id": {"$in": tids}}, {"_id": 0}).to_list(1000)
    return {d["id"]: d for d in docs}


# ---------- Plans ----------
@router.get("/training-plans")
async def list_plans(current_user: User = Depends(get_current_user)):
    plans = await db.training_plans.find({}, {"_id": 0}).sort("created_at", -1).to_list(200)
    # counts
    for p in plans:
        p["week_count"] = await db.training_weeks.count_documents({"plan_id": p["id"]})
        p["session_count"] = await db.training_sessions.count_documents({"plan_id": p["id"]})
    return plans


@router.post("/training-plans")
async def create_plan(data: PlanIn, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    plan_id = str(uuid.uuid4())
    doc = {
        "id": plan_id,
        "name": data.name,
        "group": data.group,
        "season": data.season,
        "status": data.status,
        "created_by": current_user.id,
        "created_at": now_iso(),
        "updated_at": now_iso(),
    }
    await db.training_plans.insert_one(doc)
    if data.weeks:
        await _upsert_weeks(plan_id, data.weeks)
    doc.pop("_id", None)
    return doc


@router.get("/training-plans/{plan_id}")
async def get_plan(plan_id: str, current_user: User = Depends(get_current_user)):
    plan = await db.training_plans.find_one({"id": plan_id}, {"_id": 0})
    if not plan:
        raise HTTPException(status_code=404, detail="Plan no encontrado")
    weeks = await db.training_weeks.find({"plan_id": plan_id}, {"_id": 0}).sort("week_index", 1).to_list(500)
    sessions = await db.training_sessions.find({"plan_id": plan_id}, {"_id": 0}).sort([("week_index", 1), ("created_at", 1)]).to_list(1000)
    templates = await _load_templates_for_sessions(sessions)
    # attach assignments summary
    for i, s in enumerate(sessions):
        sessions[i] = _merge_template_content(s, templates)
        assigns = await db.training_assignments.find({"session_id": s["id"]}, {"_id": 0}).to_list(500)
        swimmer_ids = []
        for a in assigns:
            swimmer_ids.extend(a.get("swimmer_ids", []))
        sessions[i]["assigned_swimmer_ids"] = list(dict.fromkeys(swimmer_ids))
        sessions[i]["assignment_count"] = len(sessions[i]["assigned_swimmer_ids"])
    return {"plan": plan, "weeks": weeks, "sessions": sessions}


@router.put("/training-plans/{plan_id}")
async def update_plan(plan_id: str, data: PlanPatch, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    upd = {k: v for k, v in data.model_dump().items() if v is not None}
    upd["updated_at"] = now_iso()
    res = await db.training_plans.update_one({"id": plan_id}, {"$set": upd})
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Plan no encontrado")
    return await db.training_plans.find_one({"id": plan_id}, {"_id": 0})


@router.delete("/training-plans/{plan_id}")
async def delete_plan(plan_id: str, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    await db.training_plans.delete_one({"id": plan_id})
    await db.training_weeks.delete_many({"plan_id": plan_id})
    sessions = await db.training_sessions.find({"plan_id": plan_id}, {"_id": 0, "id": 1}).to_list(2000)
    sids = [s["id"] for s in sessions]
    await db.training_sessions.delete_many({"plan_id": plan_id})
    if sids:
        await db.training_assignments.delete_many({"session_id": {"$in": sids}})
    return {"ok": True}


async def _upsert_weeks(plan_id: str, weeks: List[WeekIn]):
    for w in weeks:
        doc = w.model_dump()
        doc["plan_id"] = plan_id
        doc["id"] = f"{plan_id}:w:{w.week_index}"
        await db.training_weeks.update_one(
            {"plan_id": plan_id, "week_index": w.week_index},
            {"$set": doc},
            upsert=True,
        )
    # remove weeks not present
    keep = [w.week_index for w in weeks]
    if keep:
        await db.training_weeks.delete_many({"plan_id": plan_id, "week_index": {"$nin": keep}})
    else:
        await db.training_weeks.delete_many({"plan_id": plan_id})


@router.put("/training-plans/{plan_id}/weeks")
async def replace_weeks(plan_id: str, weeks: List[WeekIn], current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    plan = await db.training_plans.find_one({"id": plan_id}, {"_id": 0})
    if not plan:
        raise HTTPException(status_code=404, detail="Plan no encontrado")
    await _upsert_weeks(plan_id, weeks)
    await db.training_plans.update_one({"id": plan_id}, {"$set": {"updated_at": now_iso()}})
    return {"ok": True, "count": len(weeks)}


# ---------- Sessions ----------
@router.post("/training-plans/{plan_id}/sessions")
async def create_session(plan_id: str, data: SessionIn, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    if not await db.training_plans.find_one({"id": plan_id}, {"_id": 0, "id": 1}):
        raise HTTPException(status_code=404, detail="Plan no encontrado")
    sid = str(uuid.uuid4())
    doc = data.model_dump()
    doc.update({"id": sid, "plan_id": plan_id, "created_by": current_user.id, "created_at": now_iso(), "updated_at": now_iso()})
    await db.training_sessions.insert_one(doc)
    doc.pop("_id", None)
    doc["assigned_swimmer_ids"] = []
    doc["assignment_count"] = 0
    return doc


@router.put("/training-plans/{plan_id}/sessions/{session_id}")
async def update_session(plan_id: str, session_id: str, data: SessionIn, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    doc = data.model_dump()
    doc["updated_at"] = now_iso()
    res = await db.training_sessions.update_one({"id": session_id, "plan_id": plan_id}, {"$set": doc})
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    out = await db.training_sessions.find_one({"id": session_id}, {"_id": 0})
    assigns = await db.training_assignments.find({"session_id": session_id}, {"_id": 0}).to_list(500)
    swimmer_ids = []
    for a in assigns:
        swimmer_ids.extend(a.get("swimmer_ids", []))
    out["assigned_swimmer_ids"] = list(dict.fromkeys(swimmer_ids))
    out["assignment_count"] = len(out["assigned_swimmer_ids"])
    return out


@router.delete("/training-plans/{plan_id}/sessions/{session_id}")
async def delete_session(plan_id: str, session_id: str, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    await db.training_sessions.delete_one({"id": session_id, "plan_id": plan_id})
    await db.training_assignments.delete_many({"session_id": session_id})
    return {"ok": True}


@router.post("/training-plans/{plan_id}/sessions/{session_id}/assign")
async def assign_session(plan_id: str, session_id: str, data: AssignIn, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    sess = await db.training_sessions.find_one({"id": session_id, "plan_id": plan_id}, {"_id": 0})
    if not sess:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    # validate swimmers
    valid = await db.users.find({"id": {"$in": data.swimmer_ids}, "role": "swimmer"}, {"_id": 0, "id": 1}).to_list(500)
    valid_ids = [u["id"] for u in valid]
    # one assignment doc per session (replace)
    await db.training_assignments.delete_many({"session_id": session_id})
    doc = {
        "id": str(uuid.uuid4()),
        "session_id": session_id,
        "plan_id": plan_id,
        "week_index": sess["week_index"],
        "swimmer_ids": valid_ids,
        "assigned_by": current_user.id,
        "date": data.date or sess.get("date"),
        "status": "planned",
        "created_at": now_iso(),
    }
    await db.training_assignments.insert_one(doc)
    doc.pop("_id", None)
    return {"ok": True, "assigned_swimmer_ids": valid_ids, "assignment": doc}


@router.post("/training-plans/{plan_id}/weeks/{week_index}/sessions")
async def associate_template(plan_id: str, week_index: int, data: AssociateTemplateIn, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    if not await db.training_weeks.find_one({"plan_id": plan_id, "week_index": week_index}, {"_id": 0, "id": 1}):
        raise HTTPException(status_code=404, detail="Semana no encontrada en el plan")
    tpl = await db.training_templates.find_one({"id": data.template_id}, {"_id": 0})
    if not tpl:
        raise HTTPException(status_code=404, detail="Entreno de biblioteca no encontrado")
    already = await db.training_sessions.find_one(
        {"plan_id": plan_id, "week_index": week_index, "template_id": data.template_id},
        {"_id": 0, "id": 1},
    )
    if already:
        raise HTTPException(status_code=409, detail="Este entreno ya está asociado a esa semana")
    sid = str(uuid.uuid4())
    doc = {k: tpl[k] for k in TEMPLATE_CONTENT_FIELDS if k in tpl}
    doc.update({
        "id": sid,
        "plan_id": plan_id,
        "week_index": week_index,
        "template_id": tpl["id"],
        "date": data.date,
        "status": tpl.get("status", "draft"),
        "created_by": current_user.id,
        "created_at": now_iso(),
        "updated_at": now_iso(),
    })
    await db.training_sessions.insert_one(doc)
    doc.pop("_id", None)
    doc["assigned_swimmer_ids"] = []
    doc["assignment_count"] = 0
    return doc


# ---------- Workout library (templates) ----------
@router.get("/training-templates")
async def list_templates(
    q: str = "",
    distance: Optional[int] = None,
    specialty: Optional[Specialty] = None,
    level: Optional[WorkoutLevel] = None,
    phase: Optional[MesoPhase] = None,
    stroke: Optional[Stroke] = None,
    zone: Optional[Zone] = None,
    current_user: User = Depends(get_current_user),
):
    query: Dict[str, Any] = {}
    if q.strip():
        rx = re.compile(re.escape(q.strip()), re.IGNORECASE)
        query["$or"] = [{"title": rx}, {"objective": rx}]
    if distance is not None:
        query["distances"] = distance
    if specialty:
        query["specialty"] = specialty.value
    if level:
        query["level"] = level.value
    if phase:
        query["phase"] = phase.value
    if stroke:
        query["blocks.items.stroke"] = stroke.value
    if zone:
        query["blocks.items.zone"] = zone.value
    docs = await db.training_templates.find(query, {"_id": 0}).sort("updated_at", -1).to_list(1000)
    for d in docs:
        d["usage_count"] = await db.training_sessions.count_documents({"template_id": d["id"]})
    return docs


@router.post("/training-templates", status_code=201)
async def create_template(data: TemplateIn, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    doc = _template_doc_from_in(data)
    doc.update({
        "id": str(uuid.uuid4()),
        "created_by": current_user.id,
        "created_at": now_iso(),
        "updated_at": now_iso(),
    })
    await db.training_templates.insert_one(doc)
    doc.pop("_id", None)
    doc["usage_count"] = 0
    return doc


@router.put("/training-templates/{template_id}")
async def update_template(template_id: str, data: TemplateIn, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    doc = _template_doc_from_in(data)
    doc["updated_at"] = now_iso()
    res = await db.training_templates.update_one({"id": template_id}, {"$set": doc})
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Entreno de biblioteca no encontrado")
    out = await db.training_templates.find_one({"id": template_id}, {"_id": 0})
    out["usage_count"] = await db.training_sessions.count_documents({"template_id": template_id})
    return out


@router.delete("/training-templates/{template_id}")
async def delete_template(template_id: str, current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    sids = [s["id"] for s in await db.training_sessions.find({"template_id": template_id}, {"_id": 0, "id": 1}).to_list(2000)]
    await db.training_sessions.delete_many({"template_id": template_id})
    if sids:
        await db.training_assignments.delete_many({"session_id": {"$in": sids}})
    await db.training_templates.delete_one({"id": template_id})
    return {"ok": True, "removed_sessions": len(sids)}


# ---------- My sessions (swimmer) ----------
@router.get("/my-sessions")
async def my_sessions(current_user: User = Depends(get_current_user)):
    assigns = await db.training_assignments.find({"swimmer_ids": current_user.id}, {"_id": 0}).to_list(1000)
    sids = [a["session_id"] for a in assigns]
    sessions = await db.training_sessions.find({"id": {"$in": sids}}, {"_id": 0}).to_list(1000) if sids else []
    plans = {}
    for s in sessions:
        pid = s.get("plan_id")
        if pid and pid not in plans:
            p = await db.training_plans.find_one({"id": pid}, {"_id": 0, "id": 1, "name": 1, "group": 1})
            if p:
                plans[pid] = p
    templates = await _load_templates_for_sessions(sessions)
    by_id = {s["id"]: s for s in sessions}
    out = []
    for a in assigns:
        s = by_id.get(a["session_id"])
        if not s:
            continue
        item = {**_merge_template_content(s, templates), "assignment": a, "plan": plans.get(s.get("plan_id"))}
        out.append(item)
    # sort by date/week desc
    out.sort(key=lambda x: (x.get("assignment", {}).get("date") or "", x.get("week_index", 0)), reverse=True)
    return out


# ---------- Seed template ----------
def _seed_weeks():
    # 46 microciclos del "Plan de entrenamiento absoluto 2022-2023" (SEP-JUL)
    def w(i, month, phase, c, d, zs, tech=True):
        return {
            "week_index": i,
            "label": f"Semana {i}",
            "month": month,
            "meso_phase": phase,
            "meso_type": phase,
            "micro_type": c,
            "sessions_water": d[0],
            "sessions_dry": d[1],
            "zones": {f"z{k}": (k in zs) for k in [1, 2, 3, 4, 5, 6]},
            "tags": (["TRABAJO_TECNICO"] if tech else []) + ["VELOCIDAD_REACCION"],
            "competition": None,
            "notes": "",
            "date_start": None,
        }

    # (semana, mes, mesociclo, micro C/D, (agua, seco), zonas, trabajo_tec)
    rows = [
        (1,  "SEP", "PRE",         "C", (4, 3),  (1, 2, 6),      False),
        (2,  "SEP", "PRE",         "C", (5, 3),  (1, 2, 6),      False),
        (3,  "SEP", "PRE",         "C", (6, 3),  (1, 2, 6),      True),
        (4,  "OCT", "PRE",         "C", (6, 4),  (1, 2, 6),      False),
        (5,  "OCT", "GENERAL",     "D", (5, 4),  (1, 2, 6),      True),
        (6,  "OCT", "GENERAL",     "C", (8, 4),  (1, 2, 6),      True),
        (7,  "OCT", "GENERAL",     "C", (9, 4),  (1, 2, 6),      True),
        (8,  "NOV", "GENERAL",     "C", (7, 3),  (1, 2, 6),      True),
        (9,  "NOV", "GENERAL",     "C", (9, 4),  (1, 2, 6),      True),
        (10, "NOV", "GENERAL",     "D", (8, 3),  (1, 2, 6),      True),
        (11, "NOV", "GENERAL",     "C", (9, 4),  (1, 2, 3, 6),   True),
        (12, "DIC", "GENERAL",     "C", (9, 4),  (1, 2, 3, 6),   True),
        (13, "DIC", "GENERAL",     "C", (9, 4),  (1, 2, 3, 6),   True),
        (14, "DIC", "GENERAL",     "C", (9, 4),  (1, 2, 3, 4, 6),True),
        (15, "DIC", "GENERAL",     "D", (8, 3),  (1, 2, 3, 4, 6),True),
        (16, "ENE", "ESPECIFICO",  "C", (9, 4),  (1, 2, 3, 4, 5, 6), True),
        (17, "ENE", "ESPECIFICO",  "C", (9, 4),  (1, 2, 3, 4, 5, 6), True),
        (18, "ENE", "ESPECIFICO",  "D", (8, 3),  (1, 2, 3, 4, 5, 6), True),
        (19, "ENE", "ESPECIFICO",  "C", (9, 4),  (1, 2, 3, 4, 5, 6), True),
        (20, "FEB", "ESPECIFICO",  "C", (9, 4),  (1, 2, 3, 4, 5, 6), True),
        (21, "FEB", "ESPECIFICO",  "D", (8, 3),  (1, 2, 3, 4, 5, 6), True),
        (22, "FEB", "COMPETICION", "C", (6, 2),  (1, 2, 3, 4, 5, 6), True),
        (23, "FEB", "COMPETICION", "C", (7, 2),  (1, 2, 3, 4, 5, 6), True),
        (24, "FEB", "COMPETICION", "D", (6, 2),  (1, 2, 5, 6),   True),
        (25, "MAR", "COMPETICION", "C", (6, 1),  (1, 2, 5, 6),   True),
        (26, "MAR", "COMPETICION", "D", (3, 0),  (1, 2, 5, 6),   True),
        (27, "MAR", "COMPETICION", "C", (3, 1),  (1, 2, 6),      True),
        (28, "MAR", "GENERAL",     "C", (9, 4),  (1, 2, 6),      True),
        (29, "ABR", "GENERAL",     "C", (9, 4),  (1, 2, 6),      True),
        (30, "ABR", "GENERAL",     "C", (12, 6), (1, 2, 6),      True),
        (31, "ABR", "GENERAL",     "D", (8, 3),  (1, 2, 3, 6),   True),
        (32, "ABR", "GENERAL",     "C", (9, 4),  (1, 2, 3, 4, 6),True),
        (33, "MAY", "GENERAL",     "C", (9, 4),  (1, 2, 3, 4, 6),True),
        (34, "MAY", "GENERAL",     "C", (9, 4),  (1, 2, 3, 4, 5, 6), True),
        (35, "MAY", "GENERAL",     "D", (8, 3),  (1, 2, 3, 4, 5, 6), True),
        (36, "MAY", "ESPECIFICO",  "C", (9, 4),  (1, 2, 3, 4, 5, 6), True),
        (37, "JUN", "ESPECIFICO",  "C", (9, 4),  (1, 2, 3, 4, 5, 6), True),
        (38, "JUN", "ESPECIFICO",  "D", (8, 3),  (1, 2, 3, 5, 6), True),
        (39, "JUN", "ESPECIFICO",  "C", (9, 4),  (1, 2, 3, 4, 5, 6), True),
        (40, "JUN", "ESPECIFICO",  "C", (9, 4),  (1, 2, 3, 4, 5, 6), True),
        (41, "JUL", "ESPECIFICO",  "D", (8, 3),  (1, 2, 3, 4, 5, 6), True),
        (42, "JUL", "COMPETICION", "C", (8, 3),  (1, 2, 3, 4, 5, 6), True),
        (43, "JUL", "COMPETICION", "C", (8, 3),  (1, 2, 4, 5, 6), True),
        (44, "JUL", "COMPETICION", "C", (8, 2),  (1, 2, 5, 6),   True),
        (45, "JUL", "COMPETICION", "D", (6, 1),  (1, 2, 5, 6),   True),
        (46, "JUL", "COMPETICION", "D", (5, 0),  (1, 2, 5, 6),   True),
    ]
    return [w(i, month, phase, micro, vol, zs, tech) for (i, month, phase, micro, vol, zs, tech) in rows]


PHASE_LABEL = {"PRE":"Pre", "GENERAL":"General", "ESPECIFICO":"Específico", "COMPETICION":"Competición"}

SPECIALTY_CFG = {
    "braza": {"label":"Braza", "stroke":"braza", "short":50, "mid":100, "long":200, "rest":20,
              "tech":"2 patada / 2 coordinación / 2 completo", "focus":"ritmo de prueba y viraje"},
    "crol_sprint": {"label":"Crol sprint", "stroke":"crol", "short":25, "mid":50, "long":100, "rest":60,
                    "tech":"progresivo + salida de bloque", "focus":"velocidad máxima y reacción"},
    "crol_fondo_espalda": {"label":"Crol largas / Espalda", "stroke":"crol", "short":100, "mid":200, "long":400, "rest":20,
                           "tech":"rolido bilateral y respiración", "focus":"neg split y ritmo de fondo"},
    "espalda": {"label":"Espalda", "stroke":"espalda", "short":50, "mid":100, "long":200, "rest":25,
                "tech":"alineación, rolido y viraje", "focus":"ritmo de prueba y técnica"},
}


def _item(reps, distance_m, stroke, zone, rest_s, notes=""):
    return {"reps": reps, "distance_m": distance_m, "stroke": stroke,
            "zone": f"Z{zone}", "rest_s": rest_s, "notes": notes}


def _build_session(plan_id, week, specialty):
    cfg = SPECIALTY_CFG[specialty]
    z = week["zones"]
    descarga = week["micro_type"] == "D"
    phase = week["meso_phase"]
    k = 0.6 if descarga else 1.0
    if phase == "COMPETICION":
        k *= 0.75
    reps = lambda n: max(2, round(n * k))
    rest = lambda base: base + (30 if descarga else 0)
    stroke = cfg["stroke"]
    active_z = [n for n in range(1, 7) if z.get(f"z{n}")]
    z_label = "/".join(f"Z{n}" for n in active_z)

    blocks = [{
        "name": "Calentamiento",
        "items": [_item(1, 600 if cfg["long"] >= 400 else 400, "variado", 1, 0,
                        f"200 crol / 200 {stroke} / 200 suave") if cfg["long"] >= 400
                  else _item(1, 400, "variado", 1, 0, "200 crol + 200 " + stroke)],
    }]
    if "TRABAJO_TECNICO" in week.get("tags", []):
        blocks.append({
            "name": "Técnica",
            "items": [_item(reps(6), cfg["short"], stroke, 2, rest(cfg["rest"]), cfg["tech"])],
        })

    zone_specs = [
        (2, cfg["long"], 20, "base aeróbica, ritmo estable"),
        (3, cfg["mid"], 20, "aeróbico-umbral, neg split"),
        (4, cfg["mid"], 30, "umbral, " + cfg["focus"]),
        (5, cfg["mid"], 45, "ritmo de competición"),
        (6, cfg["short"], 90, "velocidad máxima + salida"),
    ]
    for zn, dist, r_base, notes in zone_specs:
        if not z.get(f"z{zn}"):
            continue
        n = reps(6 if zn in (2, 3) else 8)
        if zn == 2:
            n = reps(3 if dist >= 400 else 4)
        blocks.append({
            "name": {2:"Aeróbico", 3:"Aeróbico-umbral", 4:"Umbral", 5:"Ritmo de prueba", 6:"Velocidad"}[zn],
            "items": [_item(n, dist, stroke, zn, rest(r_base),
                            "recuperación activa" if descarga else notes)],
        })

    blocks.append({
        "name": "Vuelta a la calma",
        "items": [_item(1, 400 if cfg["long"] >= 400 else 200, "suave", 1, 0, "estirar y respirar")],
    })
    volume = sum(it["reps"] * it["distance_m"] for b in blocks for it in b["items"])
    tipo = "Descarga" if descarga else "Carga"
    return {
        "id": str(uuid.uuid4()),
        "plan_id": plan_id,
        "week_index": week["week_index"],
        "date": None,
        "title": f"{cfg['label']} · {PHASE_LABEL.get(phase, phase)} {tipo}",
        "specialty": specialty,
        "level": "junior/absoluto",
        "objective": f"{tipo} ({week['micro_type']}) · {z_label} · {cfg['focus']}",
        "volume_m": volume,
        "status": "published",
        "seed": True,
        "created_by": "seed",
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "blocks": blocks,
    }


def _sample_sessions(plan_id, weeks=None):
    weeks = weeks if weeks is not None else _seed_weeks()
    # Los 3 entrenos de referencia de la semana 7 (mostrados en el ejemplo)
    featured = [
        {"id":str(uuid.uuid4()),"plan_id":plan_id,"week_index":7,"date":None,"title":"Braza · técnica y ritmo","specialty":"braza","level":"junior/absoluto","objective":"Z2 técnica + Z4 ritmo de prueba","volume_m":3200,"status":"published","seed":True,"created_by":"seed","created_at":now_iso(),"updated_at":now_iso(),
         "blocks":[
            {"name":"Calentamiento","items":[{"reps":1,"distance_m":400,"stroke":"variado","zone":"Z1","rest_s":0,"notes":"200 crol + 200 braza"}]},
            {"name":"Técnica","items":[{"reps":6,"distance_m":50,"stroke":"braza","zone":"Z2","rest_s":20,"notes":"2 patada / 2 coordinación / 2 nado completo"}]},
            {"name":"Principal","items":[{"reps":8,"distance_m":100,"stroke":"braza","zone":"Z4","rest_s":30,"notes":"ritmo de prueba, controlar viraje"}]},
            {"name":"Velocidad","items":[{"reps":6,"distance_m":25,"stroke":"braza","zone":"Z6","rest_s":45,"notes":"salida + 15m explosivo"}]},
            {"name":"Vuelta a la calma","items":[{"reps":1,"distance_m":200,"stroke":"suave","zone":"Z1","rest_s":0,"notes":"estirar"}]},
         ]},
        {"id":str(uuid.uuid4()),"plan_id":plan_id,"week_index":7,"date":None,"title":"Crol sprint · velocidad","specialty":"crol_sprint","level":"junior/absoluto","objective":"Z6 velocidad + reacción","volume_m":2800,"status":"published","seed":True,"created_by":"seed","created_at":now_iso(),"updated_at":now_iso(),
         "blocks":[
            {"name":"Calentamiento","items":[{"reps":1,"distance_m":400,"stroke":"crol","zone":"Z1","rest_s":0,"notes":""},{"reps":4,"distance_m":50,"stroke":"crol","zone":"Z2","rest_s":20,"notes":"progresivo 1-4"}]},
            {"name":"Activación","items":[{"reps":4,"distance_m":25,"stroke":"crol","zone":"Z3","rest_s":30,"notes":"build"}]},
            {"name":"Principal velocidad","items":[{"reps":12,"distance_m":50,"stroke":"crol","zone":"Z6","rest_s":90,"notes":"25 máx + 25 suave"}]},
            {"name":"Potencia salidas","items":[{"reps":6,"distance_m":15,"stroke":"crol","zone":"Z6","rest_s":60,"notes":"salida de bloque + llegada"}]},
            {"name":"Vuelta a la calma","items":[{"reps":1,"distance_m":300,"stroke":"suave","zone":"Z1","rest_s":0,"notes":""}]},
         ]},
        {"id":str(uuid.uuid4()),"plan_id":plan_id,"week_index":7,"date":None,"title":"Fondo crol/espalda · aeróbico-umbral","specialty":"crol_fondo_espalda","level":"junior/absoluto","objective":"Z2 base + Z3/Z4 umbral","volume_m":5000,"status":"published","seed":True,"created_by":"seed","created_at":now_iso(),"updated_at":now_iso(),
         "blocks":[
            {"name":"Calentamiento","items":[{"reps":1,"distance_m":600,"stroke":"variado","zone":"Z1","rest_s":0,"notes":"200 crol/200 espalda/200 crol pull"}]},
            {"name":"Aeróbico","items":[{"reps":3,"distance_m":400,"stroke":"crol","zone":"Z2","rest_s":20,"notes":"ritmo estable"},{"reps":4,"distance_m":200,"stroke":"espalda","zone":"Z2","rest_s":20,"notes":"técnica de rolido"}]},
            {"name":"Umbral","items":[{"reps":5,"distance_m":200,"stroke":"crol","zone":"Z3","rest_s":20,"notes":"neg split"},{"reps":6,"distance_m":100,"stroke":"crol","zone":"Z4","rest_s":15,"notes":"a ritmo de 1500"}]},
            {"name":"Vuelta a la calma","items":[{"reps":1,"distance_m":400,"stroke":"suave","zone":"Z1","rest_s":0,"notes":"50 espalda / 50 crol"}]},
         ]},
    ]
    featured_keys = {(7, s["specialty"]) for s in featured}
    out = list(featured)
    for week in weeks:
        for specialty in SPECIALTY_CFG:
            if (week["week_index"], specialty) in featured_keys:
                continue
            out.append(_build_session(plan_id, week, specialty))
    return out


BLOCK_NAME_ALIASES = {
    "Principal velocidad": BlockName.VELOCIDAD.value,
    "Potencia salidas": BlockName.POTENCIA.value,
}


def _nearest_int_enum(enum_cls, value):
    values = [e.value for e in enum_cls]
    try:
        return enum_cls(int(value)).value
    except (ValueError, TypeError):
        return min(values, key=lambda v: abs(v - int(value)))


def _normalize_seed_template(sd: dict) -> dict:
    blocks = []
    for b in sd.get("blocks", []):
        items = []
        for it in b.get("items", []):
            items.append({
                "reps": max(1, min(100, int(it.get("reps") or 1))),
                "distance_m": _nearest_int_enum(DistanceM, it.get("distance_m") or 25),
                "stroke": Stroke(it.get("stroke")).value if it.get("stroke") in Stroke._value2member_map_ else Stroke.CROL.value,
                "zone": Zone(it["zone"]).value if it.get("zone") in Zone._value2member_map_ else None,
                "rest_s": _nearest_int_enum(RestS, it.get("rest_s") or 0),
                "notes": it.get("notes", ""),
            })
        name = BLOCK_NAME_ALIASES.get(b.get("name"), b.get("name"))
        blocks.append({
            "name": BlockName(name).value if name in BlockName._value2member_map_ else BlockName.PRINCIPAL.value,
            "items": items,
        })
    distances, volume = _template_stats(blocks)
    return {
        "title": sd["title"],
        "objective": sd.get("objective", ""),
        "specialty": Specialty(sd["specialty"]).value if sd.get("specialty") in Specialty._value2member_map_ else Specialty.COMBI.value,
        "level": WorkoutLevel(sd.get("level", "junior/absoluto")).value,
        "phase": sd.get("meso_phase") if sd.get("meso_phase") in MesoPhase._value2member_map_ else None,
        "blocks": blocks,
        "distances": distances,
        "volume_m": volume,
        "status": WorkoutStatus.PUBLISHED.value,
    }


async def _ensure_training_library(database):
    samples = _sample_sessions("library", _seed_weeks())
    seen_keys = set()
    for sd in samples:
        doc = _normalize_seed_template(sd)
        key = "featured:" + doc["specialty"] if sd.get("title") and "·" in sd["title"] and sd.get("week_index") == 7 else None
        content_key = hashlib.md5(json.dumps(doc["blocks"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
        seed_key = key or f"gen:{doc['specialty']}:{doc['phase']}:{content_key}"
        if seed_key in seen_keys:
            continue
        seen_keys.add(seed_key)
        full = {
            **doc,
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"astola:training-template:{seed_key}")),
            "seed_key": seed_key,
            "created_by": "system",
            "created_at": now_iso(),
            "updated_at": now_iso(),
        }
        await database.training_templates.update_one(
            {"id": full["id"]},
            {"$setOnInsert": full},
            upsert=True,
        )


async def ensure_training_template(database):
    """Carga la plantilla completa la primera vez; idempotente y no sobrescribe ediciones."""
    await _ensure_training_library(database)
    name = "Absoluto 2022-2023 (plantilla)"
    plan = await database.training_plans.find_one({"name": name}, {"_id": 0})
    if not plan:
        plan_id = str(uuid.uuid4())
        await database.training_plans.insert_one({
            "id": plan_id, "name": name, "group": "junior/absoluto", "season": "2022-2023",
            "status": "published", "created_by": "system", "created_at": now_iso(), "updated_at": now_iso(),
        })
    else:
        plan_id = plan["id"]
    weeks = _seed_weeks()
    for wd in weeks:
        wd["plan_id"] = plan_id
        wd["id"] = f"{plan_id}:w:{wd['week_index']}"
        await database.training_weeks.update_one(
            {"plan_id": plan_id, "week_index": wd["week_index"]},
            {"$setOnInsert": wd},
            upsert=True,
        )
    existing_keys = {(s.get("week_index"), s.get("specialty"))
                     for s in await database.training_sessions.find({"plan_id": plan_id}, {"_id": 0, "week_index": 1, "specialty": 1}).to_list(2000)}
    for sd in _sample_sessions(plan_id, weeks):
        if (sd["week_index"], sd["specialty"]) not in existing_keys:
            await database.training_sessions.insert_one(sd)


@router.post("/training-plans/seed-template")
async def seed_template(current_user: User = Depends(get_current_user)):
    require_coach(current_user)
    existing = await db.training_plans.find_one({"name": "Absoluto 2022-2023 (plantilla)"}, {"_id": 0})
    await ensure_training_template(db)
    return {"ok": True, "plan_id": existing["id"] if existing else (await db.training_plans.find_one({"name": "Absoluto 2022-2023 (plantilla)"}))["id"], "already": bool(existing)}
