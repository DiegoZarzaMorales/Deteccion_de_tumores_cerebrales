# Despliegue en Railway

## 1. Publicar los cambios

Guarda y sube estos cambios a GitHub. Railway desplegará automáticamente la rama conectada cuando detecte el `Dockerfile`.

## 2. Crear el servicio y el almacenamiento

1. En Railway, crea un proyecto con **Deploy from GitHub repo** y selecciona este repositorio.
2. En el servicio, agrega un **Volume** con Mount Path `/data`.
3. En **Settings → Networking**, usa **Generate Domain** para obtener la URL pública HTTPS.

El volumen conserva la base de datos y las imágenes de resultados entre despliegues. Los archivos DICOM subidos se guardan temporalmente y se eliminan al terminar el procesamiento. El modelo se empaqueta en la imagen Docker desde Git LFS.

## 3. Variables de entorno

Configura `SECRET_KEY` en **Service → Variables** con una clave aleatoria larga y privada. Puedes generarla localmente con:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

No publiques esa clave ni la guardes en GitHub. El Dockerfile configura las rutas de `/data`; Railway proporciona `PORT` automáticamente.

## 4. Comprobar el servicio

Abre `https://TU-DOMINIO/healthz`. Debe responder `{"status":"ok"}`.

## Modelo de IA

`models/best_model.pth` se versiona mediante Git LFS. Como el checkout de Railway puede entregar el puntero de LFS en vez del binario, el Dockerfile descarga el objeto real desde GitHub durante la construcción y lo deja en `/app/models/best_model.pth`. Cuando cambies el modelo, sube el nuevo objeto LFS a GitHub y vuelve a desplegar. Los checkpoints de entrenamiento no se copian a la imagen.

## Privacidad

Antes de usar estudios reales, revisa el consentimiento, el tratamiento de datos identificables en los DICOM y los controles de acceso. La herramienta es de apoyo y no sustituye la evaluación de un profesional médico.