# Metadatos y decisiones metodológicas

## Caso de estudio
FIFA World Cup 2022.

## Fuente
Hudl/StatsBomb Open Data.

## Unidad de red
Una selección en un partido o en una ventana temporal.

## Grafo
- dirigido;
- ponderado;
- nodo: jugador;
- arista i→j: al menos un pase completado de i a j;
- peso: número de pases completados.

## Pase completado
`pass.outcome` ausente/nulo y receptor identificado.

## Segmentación
Consciente del campo `period`.

## Comunidad
Se calcula sobre una proyección no dirigida ponderada.

## Robustez
Se resume por AUC de la fracción de la mayor componente débil tras eliminar nodos.

## GNN
Tarea exploratoria de clasificación de resultado a nivel grafo.
La etiqueta no se deriva de centralidad para evitar circularidad.
La validación usa `GroupKFold(match_id)` para impedir fuga entre los dos equipos del mismo encuentro.
