# Proyecto Integrador · HalfCheetah

Proyecto del curso **Reinforcement Learning**, UTEC. Compara **PPO** y **Dueling DQN** en `HalfCheetah-v5` (Gymnasium y MuJoCo) para estudiar cómo cambia el desempeño al retirar las posiciones y los ángulos de la observación.

**Integrantes:** Jesús Castillo y Alejandro Muñoz  
**Profesor:** D.Sc. Yván Jesús Túpac Valdivia

![Evolución de HalfCheetah en cuatro etapas del entrenamiento con PPO](assets/halfcheetah-evolucion.gif)

*Demostración de una corrida larga de PPO con observación completa. El GIF muestra cuatro checkpoints a las 80 000, 960 000, 8 millones y 24,88 millones de transiciones. Cada etapa muestra ocho segundos desde el mismo reinicio de evaluación. La comparación de algoritmos de la tabla usa el presupuesto común de 2,96 millones.*

## Instalación

Los comandos se ejecutan desde la raíz del repositorio. La cola de experimentos usa bloqueos de archivo de Unix. En Windows se puede ejecutar desde WSL.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Entrenamiento

```bash
python run_experiments.py
```

La cola ejecuta **12 corridas secuenciales** (dos algoritmos, dos observaciones y tres semillas de entrenamiento: 42, 43 y 44). Cada corrida tiene **3 700 rollouts y 2 960 000 transiciones**.

| Algoritmo | Control | Recolección por rollout |
| --- | --- | --- |
| PPO | Seis acciones continuas | Ocho entornos de 100 pasos |
| Dueling DQN | 729 combinaciones discretas de seis motores | Un entorno de 800 pasos, con reinicios al terminar cada episodio |

La observación de referencia tiene 17 componentes. La ablación conserva las nueve velocidades. Los checkpoints y registros de TensorBoard se guardan en `experiments/checkpoints/tensorboard/`. Para pausar la cola, pulsa **Ctrl+C**. Al ejecutar el mismo comando, se omiten las corridas completas y se retoma la pendiente desde su último checkpoint.

```bash
# Revisar los comandos sin entrenar
python run_experiments.py --dry-run

# Explorar los registros en TensorBoard
tensorboard --logdir experiments/checkpoints/tensorboard
```

## Evaluación y demostración

Ejemplo con el checkpoint final de PPO, observación completa y semilla de entrenamiento 42:

```bash
CHECKPOINT=experiments/checkpoints/tensorboard/ppo_full_seed42/ppo_full_seed42.pt

# Evaluación sin ventana, con las semillas de reinicio 100–104
python main.py --eval --checkpoint "$CHECKPOINT" --seed 100 --eval-episodes 5

# Demostración en una ventana de MuJoCo, si hay sesión gráfica
python main.py --checkpoint "$CHECKPOINT" --seed 100
```

Si el checkpoint no está en la copia local, genera primero los experimentos. Para evaluar otra configuración, cambia la ruta del checkpoint.

## Resultados

Resultados a **2 960 000 transiciones**, expresados como media ± margen del intervalo de confianza del 95 %. Cada corrida aporta el promedio de cinco episodios de evaluación. El intervalo se calcula entre las tres semillas de entrenamiento.

| Modelo y observación | Retorno por episodio | Velocidad X (m/s) | Desplazamiento X (m) |
| --- | ---: | ---: | ---: |
| PPO, referencia | 1 718,8 ± 647,3 | 2,05 ± 0,64 | 102,5 ± 31,9 |
| PPO, solo velocidades | 1 492,3 ± 1 086,8 | 1,82 ± 1,07 | 91,2 ± 53,5 |
| Dueling DQN, referencia | 3 079,9 ± 2 121,8 | 3,52 ± 2,14 | 176,1 ± 106,8 |
| Dueling DQN, solo velocidades | 712,4 ± 1 212,1 | 1,15 ± 1,27 | 57,7 ± 63,4 |

Dueling DQN con la observación de referencia obtuvo el mayor retorno medio al presupuesto final y mostró mayor variación entre semillas que PPO con esa misma observación. Los intervalos de las diferencias pareadas de la ablación incluyen cero.

## Reproducir las figuras y el informe

Con las 12 corridas completas, ejecuta:

```bash
python -m pip install matplotlib
python latex/results.py
cd latex
latexmk -pdf -outdir=build main.tex
```

El script reconstruye las figuras y tablas en `latex/figures/`. Para compilar se necesita LaTeX con `latexmk` y la clase Springer LNCS (`llncs.cls`). El PDF se genera en `latex/build/main.pdf`.

## Estructura

| Ruta | Contenido |
| --- | --- |
| `main.py`, `evaluation.py` | Entrenamiento, evaluación y visualización de agentes |
| `run_experiments.py` | Cola reproducible de entrenamiento |
| `models/`, `rl/` | Redes neuronales y algoritmos |
| `train/`, `utils/` | Bucles de entrenamiento, checkpoints y búfer de repetición |
| `experiments/checkpoints/tensorboard/` | Registros y checkpoints utilizados para el informe |
| [latex/main.tex](latex/main.tex) | Fuente del informe técnico |
| [Slides.pptx](Slides.pptx) | Presentación y demostraciones animadas |
