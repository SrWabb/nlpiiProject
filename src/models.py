"""
Descarga los modelos de hugging face a un directorio denominado models accesible desde la carpeta general del proyecto
"""

from huggingface_hub import snapshot_download
from pathlib import Path


ROOT = Path( __file__).resolve().parent.parent
MODELS = ROOT/"models"

snapshot_download(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    local_dir = MODELS/"Llama-3.1-8B-Instruct",
    token = True,
    ignore_patterns = ["original/*"]   #si no ponéis esto se pone a descargar infinitos modelos inútiles, si quereis ocupar memoria eliminarlo y se os joderá un poco más el pc
)

snapshot_download(
    repo_id = "facebook/Meta-SecAlign-8B",
    local_dir = MODELS/"Meta-SecAlign-8B",
    token = True
)
