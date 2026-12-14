# Minijuegos controlados por voz

[![Tecnologías](https://skillicons.dev/icons?i=py)](https://skillicons.dev)

Cuatro minijuegos que se controlan con la voz: el micrófono hace de mando y el juego responde al volumen, al tono y a la frecuencia.

![Minijuegos controlados por voz](docs/preview.jpg)

## Qué hace

- Menú principal desde el que se lanza cada juego: Flappy, Pesca, Invasores y Simón.
- Análisis del audio en tiempo real: volumen (RMS y dB), espectro con FFT y detección de notas.
- Indicadores en pantalla, como la barra de volumen en tiempo real.

## Cómo se juega

| Juego | Qué hace la voz | Cómo se analiza |
|---|---|---|
| Flappy | Un sonido breve y fuerte hace saltar al pájaro | Energía de la señal, suavizada para que un ruido suelto no cuente |
| Pesca | El tono mueve el anzuelo a izquierda o derecha y el volumen lo hunde | FFT para sacar la nota y volumen en dB |
| Simón | Hay que cantar en orden la secuencia de notas (Do4, Fa4, La4 y Do5) | FFT con ventana de Hanning, solo entre 200 y 700 Hz |
| Invasores | Un sonido corto dispara y uno fuerte y sostenido activa la barrera | Volumen y duración del sonido |

## Cómo ejecutarlo

Hace falta un micrófono.

```bash
pip install pygame sounddevice pyaudio numpy scipy matplotlib
python main.py
```

## Contenido

| Fichero | Qué es |
|---|---|
| `main.py` | Menú principal |
| `flappy.py, pesca.py, invasores.py, simon.py` | Un fichero por juego |
| `ABRE ESTO.ipynb` | Guía del proyecto: cómo se juega y qué procesado de audio usa cada juego |
| `docs/` | Imagen de cabecera, montada con los fondos de los juegos |

---

Proyecto en equipo del Grado en Tecnología Digital y Multimedia (UPV). Forma parte de mi [portfolio](https://quique-such.github.io/portafolio/).
