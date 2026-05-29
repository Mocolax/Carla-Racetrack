# Uso de `follow_waypoints_pid.py`

Este archivo explica como correr el controlador de waypoints para CARLA RaceTrack.
Esta pensado para la persona que va a ejecutar los algoritmos de los competidores.

## Archivos necesarios

- `follow_waypoints_pid.py`: controlador autonomo.
- `waypoints.csv`: trayectoria grabada que debe seguir el vehiculo.
- Servidor de CARLA abierto antes de ejecutar el script.

El script usa el diccionario `CONFIG` dentro de `follow_waypoints_pid.py`; no usa
argumentos de consola.

## Como correrlo

1. Abrir el servidor de CARLA.
2. Verificar que `PythonClient/waypoints.csv` exista.
3. Desde la raiz del proyecto o desde `PythonClient`, ejecutar:

```bash
python PythonClient/follow_waypoints_pid.py
```

Si se ejecuta desde `PythonClient`, tambien funciona:

```bash
python follow_waypoints_pid.py
```

Para detenerlo, usar `Ctrl+C`.

## Configuracion importante

Dentro de `CONFIG`, los valores principales son:

```python
'host': 'localhost',
'port': 2000,
'waypoints_csv': './waypoints.csv',
'vehicles': 0,
'pedestrians': 0,
'player_start': None,
```

- `vehicles` y `pedestrians` estan en `0` para que no aparezcan otros autos ni personas.
- `player_start: None` hace que el script escoja automaticamente el punto de salida mas cercano al primer waypoint.
- `waypoints_csv` apunta al CSV de trayectoria.

## Vueltas automaticas

No hace falta grabar muchas vueltas manualmente. El script detecta cuando la
trayectoria vuelve cerca del inicio, recorta una vuelta base y la repite
internamente.

Parametros:

```python
'loop_waypoints': True,
'route_laps': 4,
'loop_join_distance': 60.0,
'loop_min_distance_m': 200.0,
```

- `loop_waypoints`: activa el cierre automatico de la trayectoria.
- `route_laps`: cantidad de vueltas que el script genera internamente.
- `loop_join_distance`: distancia maxima permitida para unir final e inicio.
- `loop_min_distance_m`: evita cerrar la ruta demasiado pronto.

Con el `waypoints.csv` actual, el cierre detectado es aproximadamente:

```text
inicio: (-183.800537, 80.200172)
cierre: waypoint 1885
distancia al inicio: 0.58 m
largo de vuelta: 4804.4 m
```

## Cronometro de vueltas

El cronometro usa solo la posicion X,Y del vehiculo.

Linea de meta configurada:

```python
'finish_line': ((-187.0, -12.0), (-174.0, -12.0)),
'finish_zone_half_width_m': 2.5,
'lap_min_distance_m': 200.0,
```

Funcionamiento:

- El tiempo empieza cuando el carro cruza por primera vez la zona de meta.
- Una vuelta solo cuenta si vuelve a cruzar la zona despues de recorrer al menos `200 m`.
- Usa una bandera de entrada/salida para no contar varias veces mientras el carro sigue dentro de la zona.

## HUD de consola

Durante la ejecucion se imprime una sola linea actualizable con:

```text
Timer RUN | lap 1 | partial 00:23.451 | speed 132.4 km/h |
pos X -180.55 Y -12.20 | nearest wp 430/7583 target 452 |
last3 [01:15.223, 01:14.901, 01:15.010]
```

Campos:

- `Timer WAIT_META`: el cronometro aun no ha cruzado meta.
- `Timer RUN`: el cronometro esta corriendo.
- `lap`: vuelta actual.
- `partial`: tiempo parcial de la vuelta actual.
- `speed`: velocidad actual.
- `pos X/Y`: posicion del vehiculo.
- `nearest wp`: waypoint cercano.
- `target`: waypoint objetivo usado por lookahead.
- `last3`: ultimos 3 tiempos de vuelta completados.

## Ajustes rapidos para competencia

Para cambiar cantidad de vueltas:

```python
'route_laps': 1
```

Para usar otro archivo de waypoints:

```python
'waypoints_csv': './mi_archivo.csv'
```

Para limitar velocidad maxima planeada:

```python
'max_speed_kmh': 180.0
```

Para una conduccion mas conservadora en curvas:

```python
'min_curve_speed_kmh': 80.0
'speed_safety': 0.90
```

## Problemas comunes

Si no conecta:

- Verificar que CARLA este abierto.
- Verificar `host` y `port`.

Si el carro no inicia donde se espera:

- Revisar que `waypoints.csv` corresponda a RaceTrack.
- Dejar `player_start` en `None` para que busque el inicio mas cercano.

Si la ruta no se cierra bien:

- Revisar en consola el mensaje `closed waypoint loop`.
- Bajar o subir `loop_join_distance`.
- El CSV debe contener al menos una vuelta y volver cerca del punto inicial.

Si el tiempo no empieza:

- El carro debe cruzar la meta en X,Y cerca de `(-187, -12)` a `(-174, -12)`.
- Revisar que el mapa sea RaceTrack y que los waypoints pasen por esa zona.

