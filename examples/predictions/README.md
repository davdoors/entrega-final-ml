# Ejemplos para POST /predict

Estos 50 JSON se generan automáticamente al ejecutar `POST /train`.
Cada archivo contiene una reserva lista para copiar y pegar en Swagger.

1. Abre `http://127.0.0.1:8000/docs` con la API arrancada.
2. En `POST /predict`, pulsa **Try it out**.
3. Copia el contenido completo de uno de los JSON en el cuerpo de la petición.
4. Pulsa **Execute** y compara `prediction` con el resultado real de la tabla.

Envía un JSON cada vez. `0` significa que no se cancela y `1` que se cancela.
Si falta el modelo, ejecuta primero `POST /train`.

## Origen

Se extraen 50 reservas aleatorias del 20 % reservado como test, con
`random_state=42`, después de seleccionar el modelo y antes de evaluarlo.
Estas reservas quedan fuera del entrenamiento, de la selección y de la
evaluación final. Se evalúan las 23828 reservas restantes.

Los JSON no incluyen `is_canceled`, `reservation_status` ni
`reservation_status_date`. El pipeline calcula los indicadores de agente y empresa.
Los archivos se actualizan con cada entrenamiento.

## Resultados reales

La tabla contiene los resultados observados, no predicciones del modelo.
No copies esta información en el cuerpo de la petición.

| Archivo | Índice original del dataset | Resultado real (`is_canceled`) |
| --- | ---: | ---: |
| [reserva_01.json](reserva_01.json) | 112002 | 0 |
| [reserva_02.json](reserva_02.json) | 17697 | 0 |
| [reserva_03.json](reserva_03.json) | 59781 | 1 |
| [reserva_04.json](reserva_04.json) | 11977 | 1 |
| [reserva_05.json](reserva_05.json) | 118534 | 0 |
| [reserva_06.json](reserva_06.json) | 57233 | 1 |
| [reserva_07.json](reserva_07.json) | 94216 | 0 |
| [reserva_08.json](reserva_08.json) | 7560 | 1 |
| [reserva_09.json](reserva_09.json) | 38330 | 0 |
| [reserva_10.json](reserva_10.json) | 66589 | 1 |
| [reserva_11.json](reserva_11.json) | 79723 | 0 |
| [reserva_12.json](reserva_12.json) | 111035 | 0 |
| [reserva_13.json](reserva_13.json) | 116882 | 0 |
| [reserva_14.json](reserva_14.json) | 29804 | 0 |
| [reserva_15.json](reserva_15.json) | 19258 | 0 |
| [reserva_16.json](reserva_16.json) | 92842 | 0 |
| [reserva_17.json](reserva_17.json) | 64223 | 1 |
| [reserva_18.json](reserva_18.json) | 61151 | 1 |
| [reserva_19.json](reserva_19.json) | 113583 | 0 |
| [reserva_20.json](reserva_20.json) | 79534 | 1 |
| [reserva_21.json](reserva_21.json) | 93345 | 0 |
| [reserva_22.json](reserva_22.json) | 104321 | 0 |
| [reserva_23.json](reserva_23.json) | 2500 | 0 |
| [reserva_24.json](reserva_24.json) | 75658 | 1 |
| [reserva_25.json](reserva_25.json) | 15323 | 1 |
| [reserva_26.json](reserva_26.json) | 116130 | 0 |
| [reserva_27.json](reserva_27.json) | 118887 | 0 |
| [reserva_28.json](reserva_28.json) | 1192 | 0 |
| [reserva_29.json](reserva_29.json) | 114956 | 0 |
| [reserva_30.json](reserva_30.json) | 3840 | 1 |
| [reserva_31.json](reserva_31.json) | 78882 | 0 |
| [reserva_32.json](reserva_32.json) | 48814 | 1 |
| [reserva_33.json](reserva_33.json) | 74987 | 1 |
| [reserva_34.json](reserva_34.json) | 12364 | 1 |
| [reserva_35.json](reserva_35.json) | 49301 | 1 |
| [reserva_36.json](reserva_36.json) | 61983 | 1 |
| [reserva_37.json](reserva_37.json) | 62990 | 1 |
| [reserva_38.json](reserva_38.json) | 101651 | 0 |
| [reserva_39.json](reserva_39.json) | 106720 | 0 |
| [reserva_40.json](reserva_40.json) | 19779 | 0 |
| [reserva_41.json](reserva_41.json) | 8676 | 1 |
| [reserva_42.json](reserva_42.json) | 76151 | 1 |
| [reserva_43.json](reserva_43.json) | 105665 | 0 |
| [reserva_44.json](reserva_44.json) | 64393 | 1 |
| [reserva_45.json](reserva_45.json) | 14079 | 0 |
| [reserva_46.json](reserva_46.json) | 55697 | 1 |
| [reserva_47.json](reserva_47.json) | 82646 | 1 |
| [reserva_48.json](reserva_48.json) | 73523 | 1 |
| [reserva_49.json](reserva_49.json) | 18190 | 0 |
| [reserva_50.json](reserva_50.json) | 79205 | 0 |
