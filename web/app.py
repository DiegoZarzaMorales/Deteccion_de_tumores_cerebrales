# ============================================================
# FRONTEND WEB SENCILLO (Flask + HTML)
# ============================================================

import json
import os
import re
import shutil
import warnings
import uuid
from datetime import datetime, timedelta

warnings.filterwarnings(
    "ignore",
    message=r"Numpy built with MINGW-W64 on Windows 64 bits is experimental.*",
    category=Warning,
)
warnings.filterwarnings(
    "ignore",
    message=r"invalid value encountered in (exp2|nextafter|log10)",
    category=RuntimeWarning,
    module=r"numpy\.core\.getlimits",
)
from flask import (
    Flask,
    request,
    render_template,
    redirect,
    url_for,
    flash,
    jsonify,
    session,
    send_from_directory,
    Response,
    g,
)
from flask_login import (
    LoginManager,
    login_required,
    login_user,
    logout_user,
    current_user,
    user_loaded_from_cookie,
)
from werkzeug.utils import secure_filename

import pydicom
from .models import db, User, LoginHistory, Note, PatientStudy

# ------------------------------------------------------------
# Configuración de rutas, modelos
# ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.abspath(os.environ.get("DATA_DIR", BASE_DIR))
UPLOAD_FOLDER = os.path.abspath(
    os.environ.get("UPLOAD_DIR", os.path.join(BASE_DIR, "uploads"))
)
RESULTS_FOLDER = os.path.abspath(
    os.environ.get("RESULTS_DIR", os.path.join(BASE_DIR, "static", "results"))
)
MODELS_DIR = os.path.abspath(
    os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "models"))
)
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pth")
DEFAULT_MODEL_WEIGHTS = "best_model.pth"
# ---------------------------------------------------------------------------
# Selector de pesos en /main (solo desarrollo / pruebas)
# - Por defecto False: la UI muestra best_model.pth bloqueado y el servidor
#   ignora cualquier model_weights enviado por el cliente.
# - Developers: pon ALLOW_MODEL_WEIGHTS_PICKER = True aquí para poder elegir
#   cualquier .pth del menú, O bien define en el entorno:
#     ALLOW_MODEL_WEIGHTS_PICKER=1
#   (también acepta true / yes). Si la variable de entorno está definida,
#   tiene prioridad sobre el valor de abajo.
# ---------------------------------------------------------------------------
ALLOW_MODEL_WEIGHTS_PICKER = False
_env_model_picker = os.environ.get("ALLOW_MODEL_WEIGHTS_PICKER")
if _env_model_picker is not None:
    ALLOW_MODEL_WEIGHTS_PICKER = _env_model_picker.strip().lower() in {
        "1",
        "true",
        "yes",
    }
DATABASE_PATH = os.path.abspath(
    os.environ.get(
        "DATABASE_PATH", os.path.join(DATA_DIR, "tumores_cerebrales.db")
    )
)

for runtime_dir in (
    UPLOAD_FOLDER,
    RESULTS_FOLDER,
    MODELS_DIR,
    os.path.dirname(DATABASE_PATH),
):
    os.makedirs(runtime_dir, exist_ok=True)


def _ensure_runtime_directories():
    """Asegura que existan los directorios usados por la app web."""
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(RESULTS_FOLDER, exist_ok=True)


def _remove_uploaded_path(path):
    """Elimina un archivo temporal de uploads si existe."""
    try:
        if path and os.path.exists(path):
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)
    except Exception:
        pass


def _clear_uploads_folder():
    """Borra los temporales de uploads para mantener solo resultados."""
    try:
        if os.path.exists(UPLOAD_FOLDER):
            for entry in os.listdir(UPLOAD_FOLDER):
                full_path = os.path.join(UPLOAD_FOLDER, entry)
                _remove_uploaded_path(full_path)
    except Exception:
        pass


_clear_uploads_folder()


app = Flask(
    __name__,
    static_folder=os.path.join(BASE_DIR, "static"),
    template_folder=os.path.join(BASE_DIR, "templates"),
)

# Configuración de seguridad y BD
IS_PRODUCTION = bool(os.environ.get("RAILWAY_ENVIRONMENT"))
secret_key = os.environ.get("SECRET_KEY")
if IS_PRODUCTION and not secret_key:
    raise RuntimeError("Configura SECRET_KEY en las variables del servicio Railway.")
app.config["SECRET_KEY"] = secret_key or "dev-secret-key-change-in-production"
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{DATABASE_PATH}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

# Configuración de sesiones para máxima compatibilidad
secure_cookie = os.environ.get(
    "SESSION_COOKIE_SECURE", "true" if IS_PRODUCTION else "false"
)
app.config["SESSION_COOKIE_SECURE"] = secure_cookie.strip().lower() in {
    "1",
    "true",
    "yes",
}
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
# Sesión de navegador: no hay acceso persistente sin volver a escribir la contraseña.
app.config['SESSION_PERMANENT'] = False
app.permanent_session_lifetime = timedelta(hours=12)
# Desactivar cookie remember de Flask-Login (nunca autenticar sin contraseña).
app.config['REMEMBER_COOKIE_DURATION'] = timedelta(seconds=0)
app.config['REMEMBER_COOKIE_REFRESH_EACH_REQUEST'] = False

# Solo guarda usuario/correo en el formulario de login; nunca la contraseña.
REMEMBERED_LOGIN_COOKIE = "remembered_login"
REMEMBERED_LOGIN_MAX_AGE = 60 * 60 * 24 * 30  # 30 días

# Inicializar BD
db.init_app(app)

# Inicializar Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Por favor inicia sesión para acceder a esta página.'
login_manager.remember_cookie_duration = timedelta(seconds=0)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


@user_loaded_from_cookie.connect_via(app)
def _block_remember_cookie_auth(sender, user):
    """Marca intentos de auth solo por cookie remember (se rechazan en before_request)."""
    g.reject_remember_auth = True


@app.before_request
def _enforce_password_only_sessions():
    """No mantener sesiones permanentes ni autenticar sin contraseña."""
    session.permanent = False
    if getattr(g, "reject_remember_auth", False):
        logout_user()
        flash_replace("Debes iniciar sesión con tu contraseña.", "warning")
        if request.endpoint not in (None, "login", "static", "register"):
            return redirect(url_for("login"))


@app.after_request
def _strip_flask_login_remember_cookie(response):
    """Elimina cookies remember antiguas de Flask-Login en cada respuesta."""
    cookie_name = app.config.get("REMEMBER_COOKIE_NAME", "remember_token")
    if request.cookies.get(cookie_name):
        response.delete_cookie(
            cookie_name,
            path=app.config.get("REMEMBER_COOKIE_PATH", "/"),
        )
    return response


def _find_user_by_login(identifier: str):
    """Busca usuario por nombre de usuario o correo (sin distinguir mayúsculas en email)."""
    identifier = (identifier or "").strip()
    if not identifier:
        return None
    user = User.query.filter_by(username=identifier).first()
    if user:
        return user
    return User.query.filter(db.func.lower(User.email) == identifier.lower()).first()


def _apply_remembered_login_cookie(response, login_id, remember: bool):
    """Guarda o borra solo el identificador de login (nunca la contraseña)."""
    cookie_name = app.config.get("REMEMBER_COOKIE_NAME", "remember_token")
    response.delete_cookie(
        cookie_name,
        path=app.config.get("REMEMBER_COOKIE_PATH", "/"),
    )
    if remember and login_id:
        response.set_cookie(
            REMEMBERED_LOGIN_COOKIE,
            login_id,
            max_age=REMEMBERED_LOGIN_MAX_AGE,
            httponly=True,
            samesite="Lax",
            secure=bool(app.config.get("SESSION_COOKIE_SECURE")),
        )
    else:
        response.set_cookie(
            REMEMBERED_LOGIN_COOKIE,
            "",
            expires=0,
            httponly=True,
            samesite="Lax",
            secure=bool(app.config.get("SESSION_COOKIE_SECURE")),
        )
    return response

# Crear tablas si no existen
with app.app_context():
    db.create_all()
    try:
        notes_result = db.session.execute(db.text("PRAGMA table_info(notes)"))
        note_columns = {row[1] for row in notes_result.fetchall()}
        if 'patient_id' not in note_columns:
            db.session.execute(db.text("ALTER TABLE notes ADD COLUMN patient_id VARCHAR(120)"))

        patient_result = db.session.execute(db.text("PRAGMA table_info(patient_studies)"))
        patient_columns = {row[1] for row in patient_result.fetchall()}
        if 'patient_name' not in patient_columns:
            db.session.execute(db.text("ALTER TABLE patient_studies ADD COLUMN patient_name VARCHAR(160)"))
        if 'result_images' not in patient_columns:
            db.session.execute(db.text("ALTER TABLE patient_studies ADD COLUMN result_images TEXT"))

        users_result = db.session.execute(db.text("PRAGMA table_info(users)"))
        user_columns = {row[1] for row in users_result.fetchall()}
        if 'profile_image' not in user_columns:
            db.session.execute(db.text("ALTER TABLE users ADD COLUMN profile_image BLOB"))
        if 'profile_image_mime' not in user_columns:
            db.session.execute(db.text("ALTER TABLE users ADD COLUMN profile_image_mime VARCHAR(64)"))
        if 'profile_image_updated_at' not in user_columns:
            db.session.execute(
                db.text("ALTER TABLE users ADD COLUMN profile_image_updated_at DATETIME")
            )

        db.session.commit()
    except Exception:
        db.session.rollback()


ALLOWED_AVATAR_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".gif"}
ALLOWED_AVATAR_MIMES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".jfif": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
MAX_AVATAR_BYTES = 2 * 1024 * 1024  # 2 MB


@app.context_processor
def inject_avatar_helpers():
    """Expone helpers de avatar a todas las plantillas."""

    def user_avatar_url(user=None):
        user = user or current_user
        if (
            getattr(user, "is_authenticated", False)
            and getattr(user, "has_profile_image", False)
        ):
            version = ""
            if getattr(user, "profile_image_updated_at", None):
                version = user.profile_image_updated_at.strftime("%Y%m%d%H%M%S")
            return url_for("serve_profile_avatar", user_id=user.id, v=version)
        return url_for("static", filename="images/pfp-default/Default-pfp-tumoria.png")

    return {"user_avatar_url": user_avatar_url}

modelos = {}
DEVICE = None


def _import_ml_helpers():
    """Carga las utilidades de ML solo cuando se necesitan."""
    try:
        from ml.predecir import cargar_modelo, predecir_imagen
    except ImportError as exc:
        raise RuntimeError(
            "La funcionalidad de IA no está disponible en esta instalación. "
            "Si solo quieres usar la plataforma web, instala requirements-web.txt."
        ) from exc

    return cargar_modelo, predecir_imagen


def listar_modelos_disponibles():
    """Lista archivos .pth bajo models/ para el selector de la web."""
    if not os.path.isdir(MODELS_DIR):
        return []

    entries = []
    for root, _, files in os.walk(MODELS_DIR):
        for filename in sorted(files):
            if not filename.lower().endswith(".pth"):
                continue
            full_path = os.path.join(root, filename)
            rel_id = os.path.relpath(full_path, MODELS_DIR).replace("\\", "/")
            entries.append(
                {
                    "id": rel_id,
                    "label": rel_id,
                    "path": full_path,
                }
            )

    # Preferir best_model.pth al inicio de la lista si existe.
    entries.sort(key=lambda item: (0 if item["id"] == "best_model.pth" else 1, item["id"]))
    return entries


def resolver_ruta_modelo(model_id=None):
    """Resuelve un id relativo seguro a ruta absoluta dentro de models/."""
    available = {item["id"]: item for item in listar_modelos_disponibles()}
    if model_id:
        model_id = model_id.replace("\\", "/").lstrip("/")
        if model_id in available:
            return available[model_id]["path"], model_id

    if "best_model.pth" in available:
        return available["best_model.pth"]["path"], "best_model.pth"
    if available:
        first = next(iter(available.values()))
        return first["path"], first["id"]
    return MODEL_PATH, "best_model.pth"


def render_main_menu(
    images=None,
    error=None,
    summary=None,
    selected_model="unet",
    selected_weights=None,
):
    """Renderiza el menú principal incluyendo el catálogo de pesos .pth."""
    available_models = listar_modelos_disponibles()
    if not ALLOW_MODEL_WEIGHTS_PICKER:
        selected_weights = DEFAULT_MODEL_WEIGHTS
    elif selected_weights is None:
        _, selected_weights = resolver_ruta_modelo(None)
    return render_template(
        "main_menu.html",
        images=images,
        error=error,
        summary=summary,
        selected_model=selected_model,
        available_models=available_models,
        selected_weights=selected_weights,
        allow_model_weights_picker=ALLOW_MODEL_WEIGHTS_PICKER,
        default_model_weights=DEFAULT_MODEL_WEIGHTS,
    )


# ------------------------------------------------------------
# Carga perezosa del modelo
# ------------------------------------------------------------

def get_modelo(model_type="unet", model_id=None):
    global modelos, DEVICE

    try:  # No se necesita torch si no se entrenará IA en la máquina
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch no está instalado. La web puede abrir sin IA, pero la ruta /predict requiere ML."
        ) from exc

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    if model_type != "unet":
        raise ValueError("Tipo de modelo no soportado")

    model_path, resolved_id = resolver_ruta_modelo(model_id)
    cache_key = f"unet::{resolved_id}"
    if cache_key in modelos:
        return modelos[cache_key], DEVICE, resolved_id

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No se encontró un modelo entrenado en {MODELS_DIR}. Ejecuta entrenar.py primero."
        )

    cargar_modelo, _ = _import_ml_helpers()
    modelos[cache_key] = cargar_modelo(model_path, device=DEVICE)
    return modelos[cache_key], DEVICE, resolved_id


def predecir_con_modelo(model, model_type, dcm_path, device):
    _, predecir_imagen = _import_ml_helpers()
    return predecir_imagen(model, dcm_path, device=device, threshold=0.5)


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

# Colores overlay para clases BraTS (NCR / ED / ET).
_CLASS_OVERLAY_RGBA = {
    1: (1.0, 0.15, 0.15, 0.55),  # NCR
    2: (1.0, 0.92, 0.2, 0.55),   # ED
    3: (0.15, 0.45, 1.0, 0.55),  # ET
}
_CLASS_NAMES_ES = {1: "NCR", 2: "ED", 3: "ET"}
_CLASS_MEANINGS_ES = {
    1: "núcleo necrótico",
    2: "edema",
    3: "tumor realzante",
}


def _mapa_es_clases_multiclase(mapa):
    """True si el mapa parece etiquetas enteras 0–3 (no un mapa de probabilidad)."""
    if mapa is None:
        return False
    import numpy as np

    arr = np.asarray(mapa)
    if arr.ndim != 2:
        return False
    if not np.isfinite(arr).all():
        return False
    # Probabilidad binaria: valores continuos en (0,1)
    if arr.dtype.kind == "f" and arr.max() <= 1.0 and not np.allclose(arr, np.round(arr)):
        return False
    rounded = np.round(arr)
    if not np.allclose(arr, rounded):
        return False
    vals = set(int(v) for v in np.unique(rounded))
    return vals.issubset({0, 1, 2, 3}) and max(vals, default=0) <= 3


def resumen_clasificacion(mapa_clases, confianza_por_clase=None):
    """Lista de clases tumorales presentes ordenadas por área (px)."""
    import numpy as np

    if not _mapa_es_clases_multiclase(mapa_clases):
        return []
    arr = np.asarray(mapa_clases).astype(np.int64)
    confianza_por_clase = confianza_por_clase or {}
    resumen = []
    for class_id, name in _CLASS_NAMES_ES.items():
        pixels = int((arr == class_id).sum())
        if pixels > 0:
            item = {"id": class_id, "name": name, "pixels": pixels}
            if class_id in confianza_por_clase:
                item["confidence_pct"] = int(
                    round(float(confianza_por_clase[class_id]) * 100)
                )
            resumen.append(item)
    resumen.sort(key=lambda item: item["pixels"], reverse=True)
    return resumen


def _overlay_clases_rgba(mapa_clases):
    """Construye un overlay RGBA a partir del mapa de clases."""
    import numpy as np

    arr = np.asarray(mapa_clases).astype(np.int64)
    rgba = np.zeros(arr.shape + (4,), dtype=np.float32)
    for class_id, color in _CLASS_OVERLAY_RGBA.items():
        rgba[arr == class_id] = color
    return rgba


def guardar_figura_prediccion(
    img,
    mascara,
    mascara_prob=None,
    confianza=None,
    confianza_clasificacion=None,
    confianza_por_clase=None,
):
    """Genera PNG 1×3 (original | detección | clasificación) y devuelve la ruta."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "No se pudo generar la imagen de resultado porque matplotlib no está instalado. "
            "La interfaz web puede abrir sin él, pero la ruta /predict requiere esta dependencia."
        ) from exc

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Imagen original")
    axes[0].axis("off")

    axes[1].imshow(img, cmap="gray")
    axes[1].imshow(mascara, cmap="Reds", alpha=0.5)
    tumor_detectado = int(np.asarray(mascara).sum()) > 0
    titulo = "Detección: Positiva" if tumor_detectado else "Detección: Negativa"
    if confianza is not None:
        titulo = f"{titulo} ({int(round(confianza * 100))}%)"
    axes[1].set_title(titulo)
    axes[1].axis("off")

    axes[2].imshow(img, cmap="gray")
    if _mapa_es_clases_multiclase(mascara_prob):
        axes[2].imshow(_overlay_clases_rgba(mascara_prob))
        presentes = resumen_clasificacion(mascara_prob, confianza_por_clase)
        if presentes:
            if confianza_clasificacion is not None:
                axes[2].set_title(
                    f"Clasificación ({int(round(confianza_clasificacion * 100))}%)"
                )
            else:
                axes[2].set_title("Clasificación")
            legend_handles = []
            for item in presentes:
                meaning = _CLASS_MEANINGS_ES.get(item["id"], "")
                label = f"{item['name']}: {meaning}" if meaning else item["name"]
                if item.get("confidence_pct") is not None:
                    label = f"{label} ({item['confidence_pct']}%)"
                legend_handles.append(
                    Patch(
                        facecolor=_CLASS_OVERLAY_RGBA[item["id"]],
                        edgecolor="none",
                        label=label,
                    )
                )
            legend = axes[2].legend(
                handles=legend_handles,
                loc="lower right",
                fontsize=5.5,
                framealpha=0.55,
                borderpad=0.35,
                labelspacing=0.25,
                handlelength=1.0,
                handletextpad=0.4,
            )
            if legend is not None:
                legend.get_frame().set_linewidth(0.4)
                for text in legend.get_texts():
                    text.set_color("#333333")
                    text.set_alpha(0.85)
        else:
            axes[2].set_title("Clasificación: sin tumor")
    elif mascara_prob is not None:
        axes[2].imshow(mascara_prob, cmap="hot", alpha=0.65)
        axes[2].set_title("Mapa de probabilidad")
    else:
        axes[2].set_title("Clasificación no disponible")
    axes[2].axis("off")

    plt.tight_layout()

    filename = f"pred_{uuid.uuid4().hex}.png"
    out_path = os.path.join(RESULTS_FOLDER, filename)
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    return f"/static/results/{filename}"


def _meta_path_from_result_src(img_src):
    """Ruta del JSON auxiliar junto al PNG de resultado."""
    if not img_src:
        return None
    rel = str(img_src).replace("\\", "/")
    marker = "/static/results/"
    idx = rel.find(marker)
    if idx < 0:
        return None
    filename = rel[idx + len(marker) :]
    if not filename:
        return None
    stem, _ext = os.path.splitext(filename)
    return os.path.join(RESULTS_FOLDER, f"{stem}.meta.json")


def _normalizar_class_summary(class_summary):
    """Deja solo clases presentes con nombre y % para historial."""
    normalized = []
    if not class_summary:
        return normalized
    for item in class_summary:
        if not isinstance(item, dict):
            continue
        name = (item.get("name") or "").strip().upper()
        if name not in {"NCR", "ED", "ET"}:
            continue
        entry = {"id": int(item.get("id") or 0), "name": name}
        if item.get("confidence_pct") is not None:
            try:
                entry["confidence_pct"] = int(round(float(item["confidence_pct"])))
            except (TypeError, ValueError):
                pass
        normalized.append(entry)
    return normalized


def guardar_meta_resultado(img_src, area, area_mm2, class_summary=None):
    """Persiste tamaño y clases presentes junto al PNG (para historial)."""
    meta_path = _meta_path_from_result_src(img_src)
    if not meta_path:
        return
    try:
        _ensure_runtime_directories()
        with open(meta_path, "w", encoding="utf-8") as meta_file:
            json.dump(
                {
                    "src": img_src,
                    "area": int(area or 0),
                    "area_mm2": area_mm2,
                    "class_summary": _normalizar_class_summary(class_summary),
                },
                meta_file,
                ensure_ascii=False,
            )
    except OSError:
        pass


def cargar_meta_resultado(img_src):
    """Lee el meta de tamaño/clases si existe en disco."""
    meta_path = _meta_path_from_result_src(img_src)
    if not meta_path or not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as meta_file:
            data = json.load(meta_file)
        if not isinstance(data, dict):
            return None
        return {
            "area": int(data.get("area") or 0),
            "area_mm2": data.get("area_mm2"),
            "class_summary": _normalizar_class_summary(data.get("class_summary")),
        }
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def serializar_result_images(images_out):
    """Guarda por imagen: ruta + área WT + clases presentes con %."""
    payload = []
    for img in images_out:
        src = img.get("src")
        if not src:
            continue
        area = int(img.get("area") or 0)
        area_mm2 = img.get("area_mm2")
        class_summary = _normalizar_class_summary(img.get("class_summary"))
        guardar_meta_resultado(src, area, area_mm2, class_summary=class_summary)
        payload.append(
            {
                "src": src,
                "area": area,
                "area_mm2": area_mm2,
                "class_summary": class_summary,
            }
        )
    return json.dumps(payload, ensure_ascii=False) if payload else None


def parsear_result_images(raw):
    """Lee result_images (JSON nuevo o 'src|src' antiguo) y completa desde meta en disco."""
    if not raw:
        return []
    text = str(raw).strip()
    if not text:
        return []

    entries = []
    if text.startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list):
            for item in data:
                if isinstance(item, str) and item:
                    entries.append(
                        {
                            "src": item,
                            "area": 0,
                            "area_mm2": None,
                            "class_summary": [],
                            "legacy_missing_area": True,
                        }
                    )
                elif isinstance(item, dict) and item.get("src"):
                    area = int(item.get("area") or 0)
                    entries.append(
                        {
                            "src": item["src"],
                            "area": area,
                            "area_mm2": item.get("area_mm2"),
                            "class_summary": _normalizar_class_summary(
                                item.get("class_summary")
                            ),
                            "legacy_missing_area": area <= 0 and item.get("area") is None,
                        }
                    )
    else:
        entries = [
            {
                "src": src,
                "area": 0,
                "area_mm2": None,
                "class_summary": [],
                "legacy_missing_area": True,
            }
            for src in text.split("|")
            if src
        ]

    for entry in entries:
        meta = cargar_meta_resultado(entry.get("src"))
        if meta:
            if int(entry.get("area") or 0) <= 0 and int(meta.get("area") or 0) > 0:
                entry["area"] = int(meta["area"])
                entry["area_mm2"] = meta.get("area_mm2")
                entry["legacy_missing_area"] = False
            if not entry.get("class_summary") and meta.get("class_summary"):
                entry["class_summary"] = meta["class_summary"]
        if int(entry.get("area") or 0) > 0:
            entry["legacy_missing_area"] = False
        entry.setdefault("class_summary", [])
    return entries


def extraer_estadisticas_dicom(dcm_path, mascara):
    """Extrae métricas básicas útiles para el clínico."""
    try:
        # por alguna razon npQuier funciona pero no quiero eliminarle el Quier pq me da mello que ya no jale
        import numpy as npQuier

        ds = pydicom.dcmread(dcm_path)
        arr = ds.pixel_array.astype(npQuier.float32)
    except Exception:
        return {
            "area_px": int(mascara.sum()),
            "area_mm2": None,
            "side": None,
            "quality_warning": "No se pudo leer metadatos DICOM para métricas detalladas.",
        }

    h, w = arr.shape
    area_px = int(mascara.sum())

    area_mm2 = None
    spacing = getattr(ds, "PixelSpacing", None)
    if spacing is not None and len(spacing) >= 2 and area_px > 0:
        try:
            sy = float(spacing[0])
            sx = float(spacing[1])
            area_mm2 = area_px * sy * sx
        except Exception:
            area_mm2 = None

    side = None
    if area_px > 0:
        ys, xs = npQuier.nonzero(mascara)
        if len(xs) > 0:
            cx = float(xs.mean())
            side = (
                "mitad izquierda de la imagen" if cx < w / 2 else "mitad derecha de la imagen"
            )

    arr_norm = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    dyn = float(arr_norm.max() - arr_norm.min())
    quality_warning = None
    if dyn < 0.2:
        quality_warning = "Bajo contraste: el realce tumoral podría no ser claramente visible."

    return {
        "area_px": area_px,
        "area_mm2": area_mm2,
        "side": side,
        "quality_warning": quality_warning,
    }


# ------------------------------------------------------------
# Avisos del sistema (sin apilar duplicados)
# ------------------------------------------------------------

def flash_replace(message, category="message"):
    """Publica un aviso reemplazando copias idénticas pendientes (no apilar)."""
    pending = session.get("_flashes", [])
    session["_flashes"] = [(cat, text) for cat, text in pending if text != message]
    flash(message, category)


def flash_counted(msg_one, category, prefix_many, suffix_many):
    """Agrupa avisos repetidos del mismo tipo en un solo mensaje con conteo."""
    pending = session.get("_flashes", [])
    count = 1
    kept = []
    for cat, text in pending:
        if text == msg_one:
            count += 1
            continue
        if (
            isinstance(text, str)
            and text.startswith(prefix_many)
            and text.endswith(suffix_many)
        ):
            try:
                count += int(text[len(prefix_many) : -len(suffix_many)].strip())
                continue
            except ValueError:
                pass
        kept.append((cat, text))
    session["_flashes"] = kept
    if count == 1:
        flash(msg_one, category)
    else:
        flash(f"{prefix_many}{count}{suffix_many}", category)


# ------------------------------------------------------------
# Rutas de Autenticación
# ------------------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():
    """Ruta de login. 'Recuérdame' solo prellena usuario/correo; siempre exige contraseña."""
    if current_user.is_authenticated:
        return redirect(url_for("main_menu"))

    remembered_login = request.cookies.get(REMEMBERED_LOGIN_COOKIE, "") or ""

    if request.method == "POST":
        login_id = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        remember = bool(request.form.get("remember"))

        if not login_id or not password:
            flash_replace("Por favor completa todos los campos.", "danger")
            return redirect(url_for("login"))

        user = _find_user_by_login(login_id)

        if user and user.check_password(password):
            db.session.add(
                LoginHistory(
                    user_id=user.id,
                    login_date=datetime.utcnow(),
                    ip_address=request.remote_addr,
                    user_agent=(request.headers.get("User-Agent") or "")[:255],
                )
            )
            db.session.commit()

            # Nunca remember=True: la cookie de Flask-Login permitiría entrar sin contraseña.
            login_user(user, remember=False)
            session.permanent = False
            response = redirect(url_for("main_menu"))
            return _apply_remembered_login_cookie(response, login_id, remember)

        flash_replace("Usuario o contraseña incorrectos.", "danger")
        response = redirect(url_for("login"))
        return _apply_remembered_login_cookie(response, login_id if remember else None, remember)

    return render_template(
        "login.html",
        remembered_login=remembered_login,
        remember_checked=bool(remembered_login),
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    """Ruta de registro."""
    if current_user.is_authenticated:
        return redirect(url_for("main_menu"))
    
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        password_confirm = request.form.get("password_confirm", "").strip()
        
        # Validaciones
        if not username or not email or not password:
            flash_replace("Por favor completa todos los campos.", "danger")
            return redirect(url_for("register"))
        
        if len(username) < 3:
            flash_replace("El nombre de usuario debe tener al menos 3 caracteres.", "danger")
            return redirect(url_for("register"))
        
        if password != password_confirm:
            flash_replace("Las contraseñas no coinciden.", "danger")
            return redirect(url_for("register"))
        
        if len(password) < 6:
            flash_replace("La contraseña debe tener al menos 6 caracteres.", "danger")
            return redirect(url_for("register"))
        
        if User.query.filter_by(username=username).first():
            flash_replace("El nombre de usuario ya existe.", "danger")
            return redirect(url_for("register"))
        
        if User.query.filter_by(email=email).first():
            flash_replace("El email ya está registrado.", "danger")
            return redirect(url_for("register"))
        
        # Crear usuario
        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        
        flash_replace("¡Cuenta creada exitosamente! Por favor inicia sesión.", "success")
        return redirect(url_for("login"))
    
    return render_template("register.html")


@app.route("/logout")
@login_required
def logout():
    """Ruta de logout. Conserva el usuario/correo recordado; nunca la contraseña."""
    logout_user()
    flash_replace("Has cerrado sesión.", "info")
    response = redirect(url_for("login"))
    # Por si quedó una cookie remember antigua de Flask-Login.
    response.delete_cookie(
        app.config.get("REMEMBER_COOKIE_NAME", "remember_token"),
        path=app.config.get("REMEMBER_COOKIE_PATH", "/"),
    )
    return response


# ------------------------------------------------------------
# Rutas de Notas (Bloc de Notas)
# ------------------------------------------------------------

# Búsqueda (notas / historial): letras, números, espacios y puntuación básica.
_SEARCH_QUERY_RE = re.compile(r"^[\w\s\-.,:;/#()]+$", re.UNICODE)


@app.route("/notes", methods=["GET"])
@login_required
def notes():
    """Vista principal de notas, opcionalmente filtrada por paciente o búsqueda."""
    selected_patient_id = (request.args.get("patient_id") or "").strip()
    raw_q = request.args.get("q")
    search_query = (raw_q or "").strip()
    search_error = None

    # Solo validar si el usuario envió el parámetro q (pulsó Buscar).
    if raw_q is not None:
        if not search_query:
            search_error = "El recuadro de búsqueda está vacío."
            flash_replace(search_error, "warning")
        elif not _SEARCH_QUERY_RE.fullmatch(search_query):
            search_error = "El recuadro tiene caracteres no válidos."
            flash_replace(search_error, "warning")
            search_query = ""

    query = Note.query.filter_by(user_id=current_user.id)
    if selected_patient_id:
        query = query.filter(
            (Note.patient_id == selected_patient_id)
            | (
                Note.patient_id.is_(None)
                & (
                    Note.title.contains(selected_patient_id)
                    | Note.content.contains(selected_patient_id)
                )
            )
        )
    if search_query and not search_error:
        like = f"%{search_query}%"
        query = query.filter(
            Note.title.ilike(like) | Note.patient_id.ilike(like)
        )
    user_notes = query.order_by(Note.updated_at.desc()).all()

    # Notas con patient_id cuyo paciente no existe en el historial del usuario.
    linked_patient_ids = {
        note.patient_id for note in user_notes if note.patient_id
    }
    existing_patient_ids = set()
    if linked_patient_ids:
        existing_patient_ids = {
            row[0]
            for row in (
                db.session.query(PatientStudy.patient_id)
                .filter(
                    PatientStudy.user_id == current_user.id,
                    PatientStudy.patient_id.in_(linked_patient_ids),
                )
                .distinct()
                .all()
            )
        }
    missing_patient_ids = linked_patient_ids - existing_patient_ids

    return render_template(
        "notes.html",
        notes=user_notes,
        selected_patient_id=selected_patient_id,
        search_query=search_query if not search_error else (raw_q or ""),
        search_error=search_error,
        missing_patient_ids=missing_patient_ids,
    )


@app.route("/notes/create", methods=["GET", "POST"])
@login_required
def create_note():
    """Crear una nueva nota; opcionalmente vinculada a un paciente."""
    if request.method == "POST":
        title = request.form.get("title", "").strip()
        content = request.form.get("content", "").strip()
        patient_id = request.form.get("patient_id", "").strip()

        if not content:
            flash_replace("El contenido es requerido.", "danger")
            return redirect(request.referrer or url_for("notes"))

        if not title:
            title = f"Paciente: {patient_id}" if patient_id else "Nota nueva"

        note = Note(title=title, content=content, user_id=current_user.id, patient_id=patient_id or None)
        db.session.add(note)
        db.session.commit()

        flash_replace("Nota creada exitosamente.", "success")
        if patient_id:
            return redirect(url_for("notes", patient_id=patient_id))
        return redirect(url_for("notes"))

    patient_id = request.args.get("patient_id", "").strip()
    return render_template("create_note.html", patient_id=patient_id)


@app.route("/notes/<int:note_id>/edit", methods=["GET", "POST"])
@login_required
def edit_note(note_id):
    """Editar una nota existente."""
    note = Note.query.get_or_404(note_id)
    
    # Verificar que el usuario sea el propietario
    if note.user_id != current_user.id:
        flash_replace("No tienes permiso para editar esta nota.", "danger")
        return redirect(url_for("notes"))
    
    if request.method == "POST":
        title = request.form.get("title", "").strip()
        content = request.form.get("content", "").strip()
        
        if not title or not content:
            flash_replace("El título y contenido son requeridos.", "danger")
            return redirect(url_for("edit_note", note_id=note_id))
        
        note.title = title
        note.content = content
        note.updated_at = datetime.utcnow()
        db.session.commit()
        
        flash_replace("Nota actualizada exitosamente.", "success")
        return redirect(url_for("notes"))
    
    return render_template("edit_note.html", note=note)


@app.route("/notes/<int:note_id>/delete", methods=["POST"])
@login_required
def delete_note(note_id):
    """Eliminar una nota."""
    note = Note.query.get_or_404(note_id)
    
    # Verificar que el usuario sea el propietario
    if note.user_id != current_user.id:
        flash_replace("No tienes permiso para eliminar esta nota.", "danger")
        return redirect(url_for("notes"))
    
    db.session.delete(note)
    db.session.commit()
    
    flash_counted(
        "Nota eliminada exitosamente.",
        "success",
        "Se eliminaron ",
        " notas correctamente.",
    )
    return redirect(url_for("notes"))


@app.route('/pfp-default/<path:filename>')
def pfp_default(filename):
    """Sirve la imagen por defecto del perfil desde la carpeta static/images/pfp-default."""
    return send_from_directory(os.path.join(BASE_DIR, 'static', 'images', 'pfp-default'), filename)


@app.route("/static/results/<path:filename>")
@login_required
def serve_result_image(filename):
    """Sirve resultados de análisis guardados en el almacenamiento persistente."""
    return send_from_directory(RESULTS_FOLDER, filename)


@app.route("/profile/avatar/<int:user_id>")
@login_required
def serve_profile_avatar(user_id):
    """Sirve la foto de perfil almacenada en la base de datos."""
    user = User.query.get_or_404(user_id)
    if not user.profile_image:
        return redirect(
            url_for("static", filename="images/pfp-default/Default-pfp-tumoria.png")
        )
    return Response(
        user.profile_image,
        mimetype=user.profile_image_mime or "image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.route("/profile/avatar", methods=["POST"])
@login_required
def upload_profile_avatar():
    """Actualiza la foto de perfil del usuario autenticado."""
    file = request.files.get("avatar")
    if file is None or not file.filename:
        flash_replace("No se seleccionó ninguna imagen.", "danger")
        return redirect(url_for("profile"))

    filename = secure_filename(file.filename)
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_AVATAR_EXTENSIONS:
        flash_replace("Formato no permitido. Usa JPG, JFIF, PNG, WEBP o GIF.", "danger")
        return redirect(url_for("profile"))

    data = file.read()
    if not data:
        flash_replace("El archivo de imagen está vacío.", "danger")
        return redirect(url_for("profile"))
    if len(data) > MAX_AVATAR_BYTES:
        flash_replace("La imagen supera el límite de 2 MB.", "danger")
        return redirect(url_for("profile"))

    current_user.profile_image = data
    current_user.profile_image_mime = ALLOWED_AVATAR_MIMES.get(ext, "image/jpeg")
    current_user.profile_image_updated_at = datetime.utcnow()
    db.session.commit()

    flash_replace("Foto de perfil actualizada.", "success")
    return redirect(url_for("profile"))


@app.route("/profile", methods=["GET"])
@login_required
def profile():
    """Ver perfil del usuario e historial de logins.

    login_history[0] = inicio de sesión actual (el más reciente).
    login_history[1] = sesión anterior (el más reciente previo al actual).
    Solo se crea un registro en LoginHistory tras un login con contraseña válida.
    """
    login_history = (
        LoginHistory.query.filter_by(user_id=current_user.id)
        .order_by(LoginHistory.login_date.desc())
        .all()
    )
    previous_session = login_history[1] if len(login_history) > 1 else None
    return render_template(
        "profile.html",
        login_history=login_history,
        previous_session=previous_session,
    )


# ------------------------------------------------------------
# Rutas principales (protegidas con autenticación)
# ------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    """Redirige a login si no está autenticado, o a main_menu si lo está."""
    if current_user.is_authenticated:
        return redirect(url_for("main_menu"))
    return redirect(url_for("login"))


@app.route("/healthz", methods=["GET"])
def healthcheck():
    """Endpoint público para comprobar que la aplicación responde."""
    return jsonify({"status": "ok"}), 200


@app.route("/history", methods=["GET"])
@login_required
def patient_history():
    """Muestra el historial agrupado por paciente para el usuario autenticado."""
    raw_q = request.args.get("q")
    search_query = (raw_q or "").strip()
    search_error = None

    # Solo validar si el usuario envió el parámetro q (pulsó Buscar).
    if raw_q is not None:
        if not search_query:
            search_error = "El recuadro de búsqueda está vacío."
            flash_replace(search_error, "warning")
        elif not _SEARCH_QUERY_RE.fullmatch(search_query):
            search_error = "El recuadro tiene caracteres no válidos."
            flash_replace(search_error, "warning")
            search_query = ""

    studies_query = PatientStudy.query.filter_by(user_id=current_user.id)
    if search_query and not search_error:
        studies_query = studies_query.filter(
            (PatientStudy.patient_id.contains(search_query))
            | (PatientStudy.patient_name.contains(search_query))
        )

    studies = studies_query.order_by(PatientStudy.created_at.desc()).all()
    grouped = {}
    for study in studies:
        group = grouped.setdefault(
            study.patient_id,
            {
                "patient_id": study.patient_id,
                "patient_name": study.patient_name or "",
                "studies": [],
            },
        )
        if study.patient_name and not group["patient_name"]:
            group["patient_name"] = study.patient_name
        study.result_image_entries = parsear_result_images(study.result_images)
        group["studies"].append(study)

    return render_template(
        "history.html",
        grouped=list(grouped.values()),
        search_query=search_query if not search_error else (raw_q or ""),
        search_error=search_error,
    )


@app.route("/history/<string:patient_id>/name", methods=["POST"])
@login_required
def save_patient_name(patient_id):
    """Guarda o actualiza el nombre opcional de un paciente en el historial."""
    patient_name = (request.form.get("patient_name") or "").strip()
    studies = PatientStudy.query.filter_by(user_id=current_user.id, patient_id=patient_id).all()
    if not studies:
        flash_replace("No se encontraron registros para ese paciente.", "warning")
        return redirect(url_for("patient_history", q=patient_id))

    current_name = (studies[0].patient_name or "").strip()
    if not patient_name:
        flash_replace("Escribe un nombre antes de guardarlo.", "warning")
        return redirect(url_for("patient_history", q=patient_id))

    for study in studies:
        study.patient_name = patient_name

    db.session.commit()
    if current_name:
        flash_replace("Nombre del paciente actualizado correctamente.", "success")
    else:
        flash_replace("Nombre del paciente guardado correctamente.", "success")
    return redirect(url_for("patient_history", q=patient_id))


@app.route("/history/<int:study_id>/delete", methods=["POST"])
@login_required
def delete_patient_study(study_id):
    """Elimina un estudio del historial del usuario autenticado."""
    study = PatientStudy.query.filter_by(id=study_id, user_id=current_user.id).first_or_404()
    db.session.delete(study)
    db.session.commit()
    flash_counted(
        "Registro del historial eliminado correctamente.",
        "success",
        "Se eliminaron ",
        " registros del historial correctamente.",
    )
    return redirect(url_for("patient_history"))


@app.route("/main", methods=["GET"])
@login_required
def main_menu():
    return render_main_menu()


@app.route("/help", methods=["GET"])
@login_required
def help_page():
    """Muestra la guía de uso y las preguntas frecuentes."""
    return render_template("help.html")


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    model_type = (request.form.get("model_type") or "unet").strip().lower()
    if model_type not in {"unet", "yolo26"}:
        model_type = "unet"
    if ALLOW_MODEL_WEIGHTS_PICKER:
        selected_weights = (request.form.get("model_weights") or "").strip() or None
    else:
        # UI bloqueada: ignorar cualquier model_weights del cliente.
        selected_weights = DEFAULT_MODEL_WEIGHTS

    file = request.files.get("file")
    if file is None or file.filename == "":
        return render_main_menu(
            error="No se envió ningún archivo",
            selected_model=model_type,
            selected_weights=selected_weights,
        )

    patient_id = (request.form.get("patient_id") or "").strip()
    if not patient_id:
        return render_main_menu(
            error="El ID del paciente es obligatorio para guardar el historial.",
            selected_model=model_type,
            selected_weights=selected_weights,
        )

    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()

    try:
        model, device, selected_weights = get_modelo(
            model_type, model_id=selected_weights
        )
    except Exception as e:
        return render_main_menu(
            error=str(e),
            selected_model=model_type,
            selected_weights=selected_weights,
        )

    images_out = []
    _ensure_runtime_directories()
    _clear_uploads_folder()

    class Summary:
        def __init__(self):
            self.num_images = 0
            self.num_with_tumor = 0
            self.total_area_mm2 = 0.0
            self.model_type = model_type
            self.weights_id = selected_weights

    summary = Summary()

    if ext == ".dcm":
        save_path = os.path.join(UPLOAD_FOLDER, f"upload_{uuid.uuid4().hex}.dcm")
        _ensure_runtime_directories()
        file.save(save_path)

        try:
            (
                img,
                mascara,
                mascara_prob,
                confianza,
                confianza_clasificacion,
                confianza_por_clase,
            ) = predecir_con_modelo(model, model_type, save_path, device)
            confidence_pct = int(round(float(confianza) * 100))
            class_confidence_pct = (
                int(round(float(confianza_clasificacion) * 100))
                if confianza_clasificacion is not None
                else None
            )
            img_src = guardar_figura_prediccion(
                img,
                mascara,
                mascara_prob,
                confianza=confianza,
                confianza_clasificacion=confianza_clasificacion,
                confianza_por_clase=confianza_por_clase,
            )
            area = int(mascara.sum())
            stats = extraer_estadisticas_dicom(save_path, mascara)
            class_summary = resumen_clasificacion(
                mascara_prob, confianza_por_clase=confianza_por_clase
            )

            summary.num_images += 1
            if area > 0:
                summary.num_with_tumor += 1
                if stats["area_mm2"]:
                    summary.total_area_mm2 += stats["area_mm2"]

            images_out.append(
                {
                    "src": img_src,
                    "area": area,
                    "area_mm2": stats["area_mm2"],
                    "side": stats["side"],
                    "quality_warning": stats["quality_warning"],
                    "confidence_pct": confidence_pct,
                    "class_confidence_pct": class_confidence_pct,
                    "class_summary": class_summary,
                }
            )
        except Exception as e:
            _remove_uploaded_path(save_path)
            return render_main_menu(
                error=f"Error al procesar DICOM: {e}",
                selected_model=model_type,
                selected_weights=selected_weights,
            )
        finally:
            _remove_uploaded_path(save_path)

    elif ext == ".zip":
        import zipfile

        save_path = os.path.join(UPLOAD_FOLDER, f"upload_{uuid.uuid4().hex}.zip")
        extract_dir = os.path.join(UPLOAD_FOLDER, f"zip_{uuid.uuid4().hex}")
        _ensure_runtime_directories()
        file.save(save_path)

        try:
            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(save_path, "r") as zf:
                zf.extractall(extract_dir)

            dcm_paths = []
            for root, _, files in os.walk(extract_dir):
                for f in files:
                    if f.lower().endswith(".dcm"):
                        dcm_paths.append(os.path.join(root, f))

            if not dcm_paths:
                return render_main_menu(
                    error="El ZIP no contiene archivos .dcm",
                    selected_model=model_type,
                    selected_weights=selected_weights,
                )

            for dcm_path in sorted(dcm_paths)[:20]:
                try:
                    (
                        img,
                        mascara,
                        mascara_prob,
                        confianza,
                        confianza_clasificacion,
                        confianza_por_clase,
                    ) = predecir_con_modelo(model, model_type, dcm_path, device)
                    confidence_pct = int(round(float(confianza) * 100))
                    class_confidence_pct = (
                        int(round(float(confianza_clasificacion) * 100))
                        if confianza_clasificacion is not None
                        else None
                    )
                    img_src = guardar_figura_prediccion(
                        img,
                        mascara,
                        mascara_prob,
                        confianza=confianza,
                        confianza_clasificacion=confianza_clasificacion,
                        confianza_por_clase=confianza_por_clase,
                    )
                    area = int(mascara.sum())
                    stats = extraer_estadisticas_dicom(dcm_path, mascara)
                    class_summary = resumen_clasificacion(
                        mascara_prob, confianza_por_clase=confianza_por_clase
                    )

                    summary.num_images += 1
                    if area > 0:
                        summary.num_with_tumor += 1
                        if stats["area_mm2"]:
                            summary.total_area_mm2 += stats["area_mm2"]

                    images_out.append(
                        {
                            "src": img_src,
                            "area": area,
                            "area_mm2": stats["area_mm2"],
                            "side": stats["side"],
                            "quality_warning": stats["quality_warning"],
                            "confidence_pct": confidence_pct,
                            "class_confidence_pct": class_confidence_pct,
                            "class_summary": class_summary,
                        }
                    )
                except Exception:
                    continue

        except Exception as e:
            _remove_uploaded_path(save_path)
            _remove_uploaded_path(extract_dir)
            return render_main_menu(
                error=f"Error al procesar ZIP: {e}",
                selected_model=model_type,
                selected_weights=selected_weights,
            )
        finally:
            _remove_uploaded_path(save_path)
            _remove_uploaded_path(extract_dir)

    else:
        return render_main_menu(
            error="Tipo de archivo no soportado. Usa .dcm o .zip",
            selected_model=model_type,
            selected_weights=selected_weights,
        )

    if summary.num_images > 0:
        existing_study = PatientStudy.query.filter_by(user_id=current_user.id, patient_id=patient_id).order_by(PatientStudy.created_at.desc()).first()
        study = PatientStudy(
            user_id=current_user.id,
            patient_id=patient_id,
            patient_name=existing_study.patient_name if existing_study else None,
            model_type=model_type,
            source_file=filename,
            num_images=summary.num_images,
            num_with_tumor=summary.num_with_tumor,
            total_area_mm2=float(summary.total_area_mm2),
            result_summary=(
                f"Imágenes analizadas: {summary.num_images}; "
                f"Con tumor: {summary.num_with_tumor}"
            ),
            result_images=serializar_result_images(images_out),
        )
        db.session.add(study)
        db.session.commit()

    return render_main_menu(
        images=images_out,
        summary=summary if summary.num_images > 0 else None,
        selected_model=model_type,
        selected_weights=selected_weights,
    )
