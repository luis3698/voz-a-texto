# Voz a Texto — Transcriptor con detección de voces

Programa de escritorio en Python que convierte archivos de audio a texto en
formato de conversación, identificando automáticamente quién habla en cada
momento (**Voz 1**, **Voz 2**, ...).

## Características

- **Interfaz gráfica** sencilla (Tkinter, incluido con Python).
- **Transcripción robusta** con Whisper ([faster-whisper](https://github.com/SYSTRAN/faster-whisper)).
- **Detección de voces (diarización)**: embeddings de hablante ECAPA-TDNN
  (SpeechBrain) + clustering para distinguir a los participantes.
- **Formato conversación**: cada intervención lleva marca de tiempo y etiqueta
  `Voz 1`, `Voz 2`, etc.
- **Idioma del texto seleccionable**: Español, Inglés, Francés o Portugués.
  Si el idioma elegido no coincide con el del audio, se traduce
  automáticamente (requiere internet).
- **Número de voces**: automático o fijado manualmente (1 a 6).
- **Formatos de audio**: mp3, wav, m4a, flac, ogg, wma, aac, opus, mp4, webm...
- Todo el procesamiento de audio se hace **localmente en tu equipo** (solo la
  traducción opcional usa internet).

## Instalación

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> La primera vez que transcribas, el programa descargará los modelos de IA
> (Whisper y ECAPA). Después funcionan sin conexión.

## Uso

Interfaz gráfica:

```powershell
.venv\Scripts\python.exe voz_a_texto.py
```

1. Pulsa **Examinar...** y elige tu archivo de audio.
2. Elige el **idioma del texto** (Español / Inglés / Francés / Portugués).
3. (Opcional) Indica el idioma del audio, el número de voces y la precisión.
4. Pulsa **Transcribir** y espera; verás el progreso en la barra.
5. Pulsa **Guardar texto...** para exportar el resultado a `.txt`.

También puede usarse sin ventana, por línea de comandos:

```powershell
.venv\Scripts\python.exe voz_a_texto.py --cli "audio.mp3" --texto es --voces auto --modelo small --salida resultado.txt
```

## Ejemplo de salida

```
[00:00:02] Voz 1: Hola, buenos días. ¿Cómo le puedo ayudar?

[00:00:06] Voz 2: Buenos días. Llamo para preguntar por mi pedido.

[00:00:11] Voz 1: Claro, ¿me da su número de orden, por favor?
```

## Notas sobre la precisión

- **Precisión (modelo)**: `base` es el más rápido, `small` es un buen
  equilibrio (recomendado) y `medium` es el más preciso pero más lento.
- Indicar el **idioma del audio** en lugar de "Detectar automáticamente"
  mejora la calidad de la transcripción.
- Si sabes cuántas personas hablan, fija el **número de voces** en lugar de
  "Automático": la separación será más fiable.
- La detección de voces funciona mejor con audio limpio y voces que no se
  superponen al mismo tiempo.
