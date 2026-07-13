# Cómo ejecutar Voz a Texto

## Opción 1 — Doble clic (la más fácil)

Haz doble clic en el archivo:

```
Iniciar Voz a Texto.bat
```

## Opción 2 — Desde PowerShell o CMD

Abre una terminal en la carpeta del proyecto (`F:\claude code\voz a texto`) y ejecuta:

```powershell
& "F:\claude code\voz a texto\.venv\Scripts\python.exe" "F:\claude code\voz a texto\voz_a_texto.py"
```

O si ya estás dentro de la carpeta:

```powershell
.venv\Scripts\python.exe voz_a_texto.py
```

## Opción 3 — Sin ventana (línea de comandos)

Procesa un audio directamente y guarda el resultado en un `.txt`:

```powershell
.venv\Scripts\python.exe voz_a_texto.py --cli "ruta\del\audio.mp3" --texto es --voces auto --modelo small --salida resultado.txt
```

Parámetros:

| Parámetro  | Valores                          | Significado                                    |
|------------|----------------------------------|------------------------------------------------|
| `--cli`    | ruta del archivo de audio        | Audio a transcribir (mp3, wav, m4a, ogg, ...)  |
| `--texto`  | `es`, `en`, `fr`, `pt`           | Idioma del texto generado                      |
| `--audio`  | `es`, `en`, `fr`, `pt`           | Idioma del audio (omitir = detección automática) |
| `--voces`  | `auto`, `1`, `2`, `3`...         | Número de voces en la conversación             |
| `--modelo` | `base`, `small`, `medium`        | Precisión: base = rápido, medium = más preciso |
| `--salida` | ruta de un `.txt`                | Archivo donde guardar la transcripción        |

Ejemplo con el audio de prueba incluido:

```powershell
.venv\Scripts\python.exe voz_a_texto.py --cli "audio_de_prueba.wav" --texto es --voces 2 --modelo base
```

> **Nota:** la primera vez que uses cada nivel de precisión se descarga su modelo
> de IA (requiere internet una sola vez). La traducción entre idiomas también
> necesita internet; todo lo demás funciona sin conexión.
