"""
Voz a Texto — Transcriptor de audio con detección de voces (diarización).

Carga un archivo de audio, lo transcribe con Whisper (faster-whisper),
identifica quién habla en cada momento mediante embeddings de hablante
(SpeechBrain ECAPA-TDNN) + clustering, y genera el texto como una
conversación etiquetada "Voz 1", "Voz 2", etc.

El texto final puede generarse en Español, Inglés, Francés o Portugués:
si el idioma elegido no coincide con el idioma detectado en el audio,
se traduce automáticamente (requiere conexión a internet).

Uso con interfaz gráfica:
    python voz_a_texto.py

Uso por línea de comandos (sin ventana):
    python voz_a_texto.py --cli audio.mp3 --texto es --modelo base --voces auto
"""

import argparse
import os
import queue
import sys
import threading
import traceback

import numpy as np

try:
    import tkinter as tk
    from tkinter import ttk
except ImportError:  # permite usar el modo --cli sin entorno gráfico
    tk = ttk = None

APP_TITLE = "Voz a Texto — Transcriptor con detección de voces"
SAMPLE_RATE = 16000

IDIOMAS_TEXTO = {
    "Español": "es",
    "Inglés": "en",
    "Francés": "fr",
    "Portugués": "pt",
}

IDIOMAS_AUDIO = {
    "Detectar automáticamente": None,
    "Español": "es",
    "Inglés": "en",
    "Francés": "fr",
    "Portugués": "pt",
}

MODELOS = {
    "Rápido (base)": "base",
    "Equilibrado (small)": "small",
    "Máxima precisión (medium)": "medium",
}

NOMBRES_IDIOMA = {"es": "Español", "en": "Inglés", "fr": "Francés", "pt": "Portugués"}

EXTENSIONES_AUDIO = (
    ("Archivos de audio", "*.mp3 *.wav *.m4a *.flac *.ogg *.wma *.aac *.opus *.mp4 *.webm"),
    ("Todos los archivos", "*.*"),
)

# Modelos cargados en memoria (se reutilizan entre transcripciones)
_whisper_models = {}
_encoder = None
_lock_modelos = threading.Lock()


# ---------------------------------------------------------------------------
# Carga de modelos
# ---------------------------------------------------------------------------

def get_whisper(nombre_modelo):
    from faster_whisper import WhisperModel

    with _lock_modelos:
        if nombre_modelo not in _whisper_models:
            _whisper_models[nombre_modelo] = WhisperModel(
                nombre_modelo, device="cpu", compute_type="int8"
            )
        return _whisper_models[nombre_modelo]


def get_encoder():
    """Modelo ECAPA-TDNN de SpeechBrain para embeddings de hablante."""
    global _encoder
    with _lock_modelos:
        if _encoder is None:
            from speechbrain.inference.speaker import EncoderClassifier

            savedir = os.path.join(
                os.path.expanduser("~"), ".cache", "speechbrain_ecapa_voxceleb"
            )
            opciones = {}
            try:
                # En Windows los symlinks requieren privilegios: copiar en su lugar
                from speechbrain.utils.fetching import LocalStrategy

                opciones["local_strategy"] = LocalStrategy.COPY_SKIP_CACHE
            except ImportError:
                pass
            _encoder = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=savedir,
                run_opts={"device": "cpu"},
                **opciones,
            )
        return _encoder


# ---------------------------------------------------------------------------
# Etapas del procesamiento
# ---------------------------------------------------------------------------

def transcribir(ruta_audio, idioma_audio, nombre_modelo, status_cb, progress_cb):
    """Transcribe el audio y devuelve (segmentos, idioma_detectado)."""
    status_cb("Cargando modelo de transcripción (la primera vez se descarga)...")
    modelo = get_whisper(nombre_modelo)

    status_cb("Transcribiendo audio...")
    segmentos_iter, info = modelo.transcribe(
        ruta_audio,
        language=idioma_audio,
        vad_filter=True,
        beam_size=5,
    )

    duracion = max(info.duration or 0.0, 0.001)
    segmentos = []
    for seg in segmentos_iter:
        texto = seg.text.strip()
        if not texto:
            continue
        segmentos.append({"inicio": seg.start, "fin": seg.end, "texto": texto})
        progress_cb(min(seg.end / duracion, 1.0) * 60)  # transcripción = 0–60 %
        status_cb(f"Transcribiendo audio... {min(seg.end / duracion, 1.0):.0%}")

    return segmentos, info.language


def _embedding_clip(encoder, clip):
    """Embedding de un fragmento de audio (float32, 16 kHz, mono)."""
    import torch

    min_len = int(0.5 * SAMPLE_RATE)
    if len(clip) < min_len:
        reps = int(np.ceil(min_len / max(len(clip), 1)))
        clip = np.tile(clip, reps)[:min_len]

    # Fragmentos muy largos: promedio de ventanas de 10 s
    max_len = 10 * SAMPLE_RATE
    ventanas = [clip[i : i + max_len] for i in range(0, len(clip), max_len)]
    if len(ventanas) > 1 and len(ventanas[-1]) < min_len:
        ventanas = ventanas[:-1]

    embs = []
    with torch.no_grad():
        for v in ventanas:
            t = torch.from_numpy(np.ascontiguousarray(v)).float().unsqueeze(0)
            e = encoder.encode_batch(t).squeeze().cpu().numpy()
            embs.append(e / (np.linalg.norm(e) + 1e-10))
    emb = np.mean(embs, axis=0)
    return emb / (np.linalg.norm(emb) + 1e-10)


def extraer_embeddings(ruta_audio, segmentos, status_cb, progress_cb):
    """Calcula un embedding de voz por cada segmento transcrito."""
    from faster_whisper.audio import decode_audio

    status_cb("Cargando modelo de identificación de voces (la primera vez se descarga)...")
    encoder = get_encoder()

    audio = decode_audio(ruta_audio, sampling_rate=SAMPLE_RATE)
    audio = np.asarray(audio, dtype=np.float32)

    embeddings = []
    total = len(segmentos)
    for i, seg in enumerate(segmentos):
        ini = max(0, int(seg["inicio"] * SAMPLE_RATE))
        fin = min(len(audio), int(seg["fin"] * SAMPLE_RATE))
        clip = audio[ini:fin] if fin > ini else audio[ini : ini + SAMPLE_RATE]
        embeddings.append(_embedding_clip(encoder, clip))
        progress_cb(60 + (i + 1) / total * 25)  # embeddings = 60–85 %
        status_cb(f"Analizando voces... {i + 1}/{total} segmentos")

    return np.array(embeddings)


def agrupar_voces(embeddings, segmentos, n_voces=None):
    """Asigna una etiqueta de voz a cada segmento. Devuelve lista de enteros 1..N."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    from sklearn.metrics.pairwise import cosine_distances

    n = len(embeddings)
    if n == 0:
        return []
    if n == 1 or n_voces == 1:
        return [1] * n

    dist = cosine_distances(embeddings)

    if n == 2:
        etiquetas = [0, 1] if (n_voces == 2 or (n_voces is None and dist[0, 1] > 0.45)) else [0, 0]
    elif n_voces is not None:
        k = min(n_voces, n)
        etiquetas = AgglomerativeClustering(
            n_clusters=k, metric="cosine", linkage="average"
        ).fit_predict(embeddings)
    else:
        # Automático: ¿una sola voz?
        distancias = dist[np.triu_indices(n, k=1)]
        if float(np.mean(distancias)) < 0.30:
            return [1] * n
        # Probar k = 2..6 y elegir el mejor coeficiente de silueta
        mejor_k, mejor_score, mejor_labels = 2, -1.0, None
        for k in range(2, min(6, n - 1) + 1):
            labels_k = AgglomerativeClustering(
                n_clusters=k, metric="cosine", linkage="average"
            ).fit_predict(embeddings)
            score = silhouette_score(embeddings, labels_k, metric="cosine")
            if score > mejor_score:
                mejor_k, mejor_score, mejor_labels = k, score, labels_k
        etiquetas = mejor_labels

    etiquetas = list(etiquetas)

    # Suavizado: segmento corto rodeado por la misma voz se reasigna a ella
    for i in range(1, n - 1):
        dur = segmentos[i]["fin"] - segmentos[i]["inicio"]
        if etiquetas[i - 1] == etiquetas[i + 1] != etiquetas[i] and dur < 1.0:
            etiquetas[i] = etiquetas[i - 1]

    # Renumerar en orden de aparición: la primera voz que habla es "Voz 1"
    orden = {}
    finales = []
    for e in etiquetas:
        if e not in orden:
            orden[e] = len(orden) + 1
        finales.append(orden[e])
    return finales


def fusionar_bloques(segmentos, voces):
    """Une segmentos consecutivos de la misma voz en bloques de conversación."""
    bloques = []
    for seg, voz in zip(segmentos, voces):
        if bloques and bloques[-1]["voz"] == voz:
            bloques[-1]["texto"] += " " + seg["texto"]
            bloques[-1]["fin"] = seg["fin"]
        else:
            bloques.append(
                {
                    "voz": voz,
                    "inicio": seg["inicio"],
                    "fin": seg["fin"],
                    "texto": seg["texto"],
                }
            )
    return bloques


def _traducir_texto(traductor, texto):
    """Traduce un texto respetando el límite de tamaño del servicio."""
    LIMITE = 4000
    if len(texto) <= LIMITE:
        return traductor.translate(texto) or texto
    partes, actual = [], ""
    for frase in texto.split(". "):
        candidato = (actual + ". " + frase) if actual else frase
        if len(candidato) > LIMITE and actual:
            partes.append(actual)
            actual = frase
        else:
            actual = candidato
    if actual:
        partes.append(actual)
    return ". ".join(traductor.translate(p) or p for p in partes)


def traducir_bloques(bloques, idioma_origen, idioma_destino, status_cb, progress_cb):
    """Traduce los bloques si el idioma destino difiere del origen."""
    if not bloques or idioma_origen == idioma_destino:
        progress_cb(100)
        return bloques, None

    try:
        from deep_translator import GoogleTranslator

        traductor = GoogleTranslator(source=idioma_origen or "auto", target=idioma_destino)
        total = len(bloques)
        for i, b in enumerate(bloques):
            b["texto"] = _traducir_texto(traductor, b["texto"])
            progress_cb(90 + (i + 1) / total * 10)
            status_cb(f"Traduciendo... {i + 1}/{total}")
        return bloques, None
    except Exception as e:
        aviso = (
            "No se pudo traducir el texto (¿hay conexión a internet?). "
            f"Se muestra en el idioma original del audio. Detalle: {e}"
        )
        return bloques, aviso


def formato_tiempo(segundos):
    s = int(round(segundos))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def formatear_conversacion(bloques):
    lineas = []
    for b in bloques:
        lineas.append(f"[{formato_tiempo(b['inicio'])}] Voz {b['voz']}: {b['texto']}")
    return "\n\n".join(lineas)


def procesar_audio(
    ruta_audio,
    idioma_texto="es",
    idioma_audio=None,
    n_voces=None,
    nombre_modelo="small",
    status_cb=lambda msg: None,
    progress_cb=lambda pct: None,
):
    """Ejecuta todo el proceso y devuelve (texto_final, resumen, aviso)."""
    segmentos, idioma_detectado = transcribir(
        ruta_audio, idioma_audio, nombre_modelo, status_cb, progress_cb
    )
    if not segmentos:
        return "", "No se detectó voz en el audio.", None

    embeddings = extraer_embeddings(ruta_audio, segmentos, status_cb, progress_cb)

    status_cb("Identificando quién habla en cada momento...")
    voces = agrupar_voces(embeddings, segmentos, n_voces)
    progress_cb(90)

    bloques = fusionar_bloques(segmentos, voces)
    bloques, aviso = traducir_bloques(
        bloques, idioma_detectado, idioma_texto, status_cb, progress_cb
    )

    texto = formatear_conversacion(bloques)
    idioma_nombre = NOMBRES_IDIOMA.get(idioma_detectado, idioma_detectado)
    resumen = (
        f"Idioma detectado en el audio: {idioma_nombre}  |  "
        f"Voces detectadas: {max(voces)}  |  Intervenciones: {len(bloques)}"
    )
    progress_cb(100)
    return texto, resumen, aviso


# ---------------------------------------------------------------------------
# Interfaz gráfica
# ---------------------------------------------------------------------------

class App:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("860x640")
        self.root.minsize(720, 520)

        self.ruta_audio = None
        self.cola = queue.Queue()
        self.procesando = False

        self._construir_ui()
        self._revisar_cola()

    def _construir_ui(self):
        estilo = ttk.Style()
        try:
            estilo.theme_use("vista")
        except Exception:
            pass

        cont = ttk.Frame(self.root, padding=12)
        cont.pack(fill="both", expand=True)

        # --- Archivo ---
        fila_archivo = ttk.Frame(cont)
        fila_archivo.pack(fill="x", pady=(0, 10))
        ttk.Label(fila_archivo, text="Archivo de audio:").pack(side="left")
        self.var_archivo = tk.StringVar(value="(ningún archivo seleccionado)")
        ttk.Entry(
            fila_archivo, textvariable=self.var_archivo, state="readonly"
        ).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(
            fila_archivo, text="Examinar...", command=self.seleccionar_archivo
        ).pack(side="left")

        # --- Opciones ---
        fila_opc = ttk.Frame(cont)
        fila_opc.pack(fill="x", pady=(0, 10))

        def combo(parent, etiqueta, valores, defecto, ancho=22):
            marco = ttk.Frame(parent)
            marco.pack(side="left", padx=(0, 16))
            ttk.Label(marco, text=etiqueta).pack(anchor="w")
            var = tk.StringVar(value=defecto)
            cb = ttk.Combobox(
                marco, textvariable=var, values=valores, state="readonly", width=ancho
            )
            cb.pack()
            return var

        self.var_idioma_texto = combo(
            fila_opc, "Idioma del texto:", list(IDIOMAS_TEXTO), "Español", 18
        )
        self.var_idioma_audio = combo(
            fila_opc, "Idioma del audio:", list(IDIOMAS_AUDIO), "Detectar automáticamente", 22
        )
        self.var_voces = combo(
            fila_opc,
            "Número de voces:",
            ["Automático", "1", "2", "3", "4", "5", "6"],
            "Automático",
            12,
        )
        self.var_modelo = combo(
            fila_opc, "Precisión:", list(MODELOS), "Equilibrado (small)", 22
        )

        # --- Botones ---
        fila_botones = ttk.Frame(cont)
        fila_botones.pack(fill="x", pady=(0, 10))
        self.btn_transcribir = ttk.Button(
            fila_botones, text="▶  Transcribir", command=self.iniciar
        )
        self.btn_transcribir.pack(side="left")
        self.btn_guardar = ttk.Button(
            fila_botones, text="💾  Guardar texto...", command=self.guardar, state="disabled"
        )
        self.btn_guardar.pack(side="left", padx=8)

        # --- Progreso ---
        self.barra = ttk.Progressbar(cont, maximum=100)
        self.barra.pack(fill="x", pady=(0, 4))
        self.var_estado = tk.StringVar(
            value="Selecciona un archivo de audio y pulsa Transcribir."
        )
        ttk.Label(cont, textvariable=self.var_estado, foreground="#555").pack(anchor="w")

        # --- Resultado ---
        from tkinter.scrolledtext import ScrolledText

        self.texto = ScrolledText(cont, wrap="word", font=("Segoe UI", 11))
        self.texto.pack(fill="both", expand=True, pady=(8, 0))
        self.texto.configure(state="disabled")

    # -- acciones -----------------------------------------------------------

    def seleccionar_archivo(self):
        from tkinter import filedialog

        ruta = filedialog.askopenfilename(
            title="Selecciona un archivo de audio", filetypes=EXTENSIONES_AUDIO
        )
        if ruta:
            self.ruta_audio = ruta
            self.var_archivo.set(ruta)
            self.var_estado.set("Archivo listo. Pulsa Transcribir.")

    def iniciar(self):
        from tkinter import messagebox

        if self.procesando:
            return
        if not self.ruta_audio or not os.path.isfile(self.ruta_audio):
            messagebox.showwarning(APP_TITLE, "Primero selecciona un archivo de audio.")
            return

        self.procesando = True
        self.btn_transcribir.configure(state="disabled")
        self.btn_guardar.configure(state="disabled")
        self.barra["value"] = 0
        self._mostrar_texto("")

        idioma_texto = IDIOMAS_TEXTO[self.var_idioma_texto.get()]
        idioma_audio = IDIOMAS_AUDIO[self.var_idioma_audio.get()]
        voces = self.var_voces.get()
        n_voces = None if voces == "Automático" else int(voces)
        modelo = MODELOS[self.var_modelo.get()]

        hilo = threading.Thread(
            target=self._trabajo,
            args=(self.ruta_audio, idioma_texto, idioma_audio, n_voces, modelo),
            daemon=True,
        )
        hilo.start()

    def _trabajo(self, ruta, idioma_texto, idioma_audio, n_voces, modelo):
        try:
            texto, resumen, aviso = procesar_audio(
                ruta,
                idioma_texto=idioma_texto,
                idioma_audio=idioma_audio,
                n_voces=n_voces,
                nombre_modelo=modelo,
                status_cb=lambda m: self.cola.put(("estado", m)),
                progress_cb=lambda p: self.cola.put(("progreso", p)),
            )
            self.cola.put(("fin", (texto, resumen, aviso)))
        except Exception:
            self.cola.put(("error", traceback.format_exc()))

    def _revisar_cola(self):
        from tkinter import messagebox

        try:
            while True:
                tipo, dato = self.cola.get_nowait()
                if tipo == "estado":
                    self.var_estado.set(dato)
                elif tipo == "progreso":
                    self.barra["value"] = dato
                elif tipo == "fin":
                    texto, resumen, aviso = dato
                    self._mostrar_texto(texto)
                    self.var_estado.set(resumen)
                    self.procesando = False
                    self.btn_transcribir.configure(state="normal")
                    if texto:
                        self.btn_guardar.configure(state="normal")
                    if aviso:
                        messagebox.showwarning(APP_TITLE, aviso)
                elif tipo == "error":
                    self.procesando = False
                    self.btn_transcribir.configure(state="normal")
                    self.var_estado.set("Ocurrió un error durante el procesamiento.")
                    messagebox.showerror(APP_TITLE, f"Error:\n\n{dato}")
        except queue.Empty:
            pass
        self.root.after(100, self._revisar_cola)

    def _mostrar_texto(self, texto):
        self.texto.configure(state="normal")
        self.texto.delete("1.0", "end")
        self.texto.insert("1.0", texto)
        self.texto.configure(state="disabled")

    def guardar(self):
        from tkinter import filedialog, messagebox

        contenido = self.texto.get("1.0", "end").strip()
        if not contenido:
            return
        base = os.path.splitext(os.path.basename(self.ruta_audio or "transcripcion"))[0]
        ruta = filedialog.asksaveasfilename(
            title="Guardar transcripción",
            defaultextension=".txt",
            initialfile=f"{base}_transcripcion.txt",
            filetypes=[("Archivo de texto", "*.txt")],
        )
        if ruta:
            with open(ruta, "w", encoding="utf-8") as f:
                f.write(contenido)
            messagebox.showinfo(APP_TITLE, f"Transcripción guardada en:\n{ruta}")


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

def main_cli(args):
    def status(msg):
        print(f"  {msg}", flush=True)

    n_voces = None if args.voces == "auto" else int(args.voces)
    texto, resumen, aviso = procesar_audio(
        args.archivo,
        idioma_texto=args.texto,
        idioma_audio=args.audio,
        n_voces=n_voces,
        nombre_modelo=args.modelo,
        status_cb=status,
        progress_cb=lambda p: None,
    )
    print("\n" + "=" * 70)
    print(resumen)
    if aviso:
        print(f"AVISO: {aviso}")
    print("=" * 70 + "\n")
    print(texto)
    if args.salida:
        with open(args.salida, "w", encoding="utf-8") as f:
            f.write(texto)
        print(f"\nGuardado en: {args.salida}")


def main():
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--cli", dest="archivo", help="Procesar este archivo sin abrir la ventana")
    parser.add_argument("--texto", default="es", choices=["es", "en", "fr", "pt"],
                        help="Idioma del texto generado")
    parser.add_argument("--audio", default=None, choices=["es", "en", "fr", "pt"],
                        help="Idioma del audio (por defecto: detección automática)")
    parser.add_argument("--voces", default="auto",
                        help="Número de voces: auto, 1, 2, 3...")
    parser.add_argument("--modelo", default="small", choices=["base", "small", "medium"],
                        help="Modelo Whisper a usar")
    parser.add_argument("--salida", default=None, help="Guardar el resultado en este archivo .txt")
    args = parser.parse_args()

    if args.archivo:
        main_cli(args)
    else:
        root = tk.Tk()
        App(root)
        root.mainloop()


if __name__ == "__main__":
    main()
