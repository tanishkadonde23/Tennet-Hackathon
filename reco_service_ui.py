# filename: reco_service_ui.py

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import vstack
import uvicorn

app = FastAPI(title="WorkChain Reco Engine with UI")

# In-memory DB
workers = {}   # {id: {"profile": str, "vector": ...}}
tasks = {}     # {id: {"desc": str, "vector": ...}}

# TF-IDF
vectorizer = TfidfVectorizer()
corpus = []

# Templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# ---------- UTILS ----------
def rebuild_vectors():
    """Recompute TF-IDF vectors whenever new workers/tasks are added."""
    global corpus, workers, tasks, vectorizer
    corpus = [w["profile"] for w in workers.values()] + [t["desc"] for t in tasks.values()]
    if not corpus:
        return
    vectorizer.fit(corpus)
    for wid, w in workers.items():
        workers[wid]["vector"] = vectorizer.transform([w["profile"]])
    for tid, t in tasks.items():
        tasks[tid]["vector"] = vectorizer.transform([t["desc"]])


# ---------- ROUTES ----------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "workers": workers, "tasks": tasks},
    )


@app.post("/add_worker/")
def add_worker(
    id: str = Form(...),
    skills: str = Form(...),
    languages: str = Form(...),
):
    profile_text = f"{skills} {languages}"
    workers[id] = {"profile": profile_text, "vector": None}
    rebuild_vectors()
    return RedirectResponse(url="/", status_code=303)


@app.post("/add_task/")
def add_task(
    id: str = Form(...),
    description: str = Form(...),
    skills_required: str = Form(...),
    languages_required: str = Form(...),
):
    desc_text = f"{description} {skills_required} {languages_required}"
    tasks[id] = {"desc": desc_text, "vector": None}
    rebuild_vectors()
    return RedirectResponse(url="/", status_code=303)


@app.get("/recommend/{worker_id}", response_class=HTMLResponse)
def recommend(worker_id: str, request: Request, top_n: int = 5):
    if worker_id not in workers:
        return templates.TemplateResponse(
            "recommend.html", {"request": request, "error": "Worker not found"}
        )

    worker_vec = workers[worker_id]["vector"]
    if worker_vec is None:
        return templates.TemplateResponse(
            "recommend.html",
            {"request": request, "error": "Worker has no profile vector"},
        )

    if not tasks:
        return templates.TemplateResponse(
            "recommend.html", {"request": request, "error": "No tasks available"}
        )

    task_ids = list(tasks.keys())
    task_vecs = vstack([tasks[tid]["vector"] for tid in task_ids])  # ✅ FIXED

    sims = cosine_similarity(worker_vec, task_vecs).flatten()
    ranked_idx = sims.argsort()[::-1][:top_n]

    recommendations = [
        {"task_id": task_ids[i], "score": round(float(sims[i]), 3)}
        for i in ranked_idx
    ]

    return templates.TemplateResponse(
        "recommend.html",
        {
            "request": request,
            "worker_id": worker_id,
            "recommendations": recommendations,
        },
    )


if __name__ == "__main__":
    uvicorn.run("reco_service_ui:app", host="0.0.0.0", port=8000, reload=True)
