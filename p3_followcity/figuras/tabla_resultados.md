| Controlador | Recorridos | Completados | Contactos | Paradas superadas | Pasos fuera de carril (%) | Salidas de carril | Separación en banda (%) | Separación media (m) | Desviación media (°) | Duración media (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Control a mano | 3 | 0/3 | 3 | 0/0 | 4,6 | 7 | 91,9 | 0,352 | 6,3 | 15,8 |
| SAC v1 | 5 | 0/5 | 0 | 2/5 | 5,4 | 3 | 33,2 | 0,520 | 3,4 | 25,9 |
| SAC v2 | 5 | 0/5 | 0 | 8/10 | 6,1 | 5 | 62,8 | 0,429 | 8,6 | 73,7 |
| SAC v3 | 5 | 1/5 | 0 | 7/9 | 5,1 | 6 | 50,7 | 0,455 | 4,6 | 61,0 |
| SAC v4 (final) | 7 | 6/7 | 0 | 24/27 | 2,0 | 11 | 70,8 | 0,392 | 7,1 | 118,1 |

Notas:
- Control a mano: controlador heurístico (sin aprendizaje), mismo protocolo de 120 s. Sustituir por una evaluación con el perfil final (ver figuras/LEEME.md).
- SAC v1: 300 episodios de 60 s; sin término de acercamiento.
- SAC v2: 300 episodios de 60 s; con acercamiento y tolerancia de carril con el guía cerca.
- SAC v3: 300 episodios de 120 s; margen del guía 15 %; parada por carril a los 2 s.
- SAC v4 (final): v3 + 69 episodios con parada por carril a los 4 s (369 en total).
