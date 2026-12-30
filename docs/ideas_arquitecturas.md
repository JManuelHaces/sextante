# Ideas para una arquitectura de SAE nueva

Cuatro variantes de Matryoshka. Cada una sale de algo que observamos en las corridas 1 a 3 con MedGemma 4B. Las
dos primeras son las más baratas y las mejor motivadas. Antes de elegir hay que revisar los trabajos previos
(sección final), porque ya existen variantes jerárquicas y *crosscoders*.

> Los diagramas de flujo usan Mermaid: se ven en GitHub, y en VS Code con la extensión
> *Markdown Preview Mermaid Support*.

## Parte 1. Cómo funcionan las SAEs que usamos

Todo lo de esta parte describe el código de `src/sextante/sae/` (`model.py`, `train.py`) con la configuración de
las corridas 1 a 3.

### Qué entra

Un **vector por token**: el flujo residual de MedGemma 4B en la capa 17, 2,560 números.

- Para cada estudio, MedGemma lee la radiografía (256 tokens de imagen, uno por parche de 16 × 16), el prompt y el
  reporte del radiólogo (*teacher forcing*). Cada uno de esos tokens produce un vector.
- La SAE no sabe de qué estudio viene un vector, ni si es imagen o texto. Entrena con lotes de **4,096 tokens
  mezclados** al azar.
- Antes de entrar, cada vector se multiplica por una escala fija `s`, elegida para que la norma media sea √2560.
  El primer token de cada estudio (BOS) se excluye porque su norma es enorme.

### Qué se hace, paso a paso (igual en las cuatro)

```mermaid
flowchart LR
    x["x<br/>[2,560]"] --> s["× s<br/>(escala fija)"]
    s --> c["− b_dec<br/>(centrar)"]
    c --> e["× W_enc + b_enc<br/>[2,560 × 16,384]"]
    e --> pre["pre-activaciones<br/>[16,384]"]
    pre --> act["REGLA DE<br/>ACTIVACIÓN"]
    act --> f["f: latentes<br/>[16,384], casi todos 0"]
    f --> d["× W_dec + b_dec<br/>[16,384 × 2,560]"]
    d --> xh["x̂ / s<br/>[2,560]"]
```

| Paso | Operación | Forma | Qué significa |
| --- | --- | --- | --- |
| 1 | `x_s = s · x` | [2,560] | Normalizar la escala |
| 2 | `pre = (x_s − b_dec) · W_enc + b_enc` | [16,384] | Un puntaje por latente: "cuánto se parece este token al concepto i" |
| 3 | `f = regla(pre)` | [16,384] | Se queda con unos pocos puntajes (≈ L0) y el resto en 0. **Es lo único que cambia entre arquitecturas** |
| 4 | `x̂_s = f · W_dec + b_dec` | [2,560] | Suma de las direcciones de los latentes activos, pesadas por su activación |
| 5 | `x̂ = x̂_s / s` | [2,560] | De vuelta a las unidades del modelo |

**Lo que se aprende** (unos 84 M de parámetros):

- `W_enc` [2,560 × 16,384]: cómo detectar cada concepto.
- `W_dec` [16,384 × 2,560]: cada fila es la **dirección** de un latente en el residual, con norma 1. Es lo que se
  suma o se quita en una intervención.
- `b_enc` [16,384] y `b_dec` [2,560]: sesgos. `b_dec` empieza en la media de los datos.
- Solo JumpReLU: un umbral `θ` por latente [16,384].

**Cómo se entrena:**

- Optimizador Adam con tasa de aprendizaje 2·10⁻⁴: crece los primeros 1,000 pasos y baja a 0 en el último 20 %.
- 2,441 pasos de 4,096 tokens, o sea 10 M de tokens.
- `W_enc` empieza como la transpuesta de `W_dec`.
- Después de cada paso, las filas de `W_dec` se vuelven a normalizar a 1.

### Qué sale

- **`f`**: qué conceptos hay en el token y con qué intensidad. Es lo que interpretamos.
- **`x̂`**: la reconstrucción. Con ella se mide qué tan fiel es la SAE (EV, y la pérdida del modelo al sustituir
  `x` por `x̂`).

Cómo usamos `f` en los análisis:

| Análisis | Qué hace con `f` |
| --- | --- |
| Sondas dispersas | Predicen un hallazgo con solo k columnas de `f` (máximo por estudio) |
| Mapas en la imagen | Toman el latente i en los 256 parches de la imagen → rejilla de 16 × 16 |
| Absorción | ¿El latente principal está en 0 cuando el concepto sí está? ¿Otro latente lo cubre? |
| Intervención | `x' = x + (f' − f) · W_dec / s`: se cambia solo la contribución de los latentes editados y se conserva el error de la SAE |

### La regla de activación y la pérdida de cada arquitectura

| | TopK | BatchTopK | JumpReLU | Matryoshka |
| --- | --- | --- | --- | --- |
| **Regla al entrenar** | Por token, los k mayores de `pre` | Los k × 4,096 mayores de todo el lote | `f_i = pre_i` si `pre_i > θ_i`, si no 0 | Igual que BatchTopK |
| **Regla en uso** | La misma | Umbral global τ (promedio móvil del menor valor que se quedaba) | La misma | Igual que BatchTopK |
| **Pérdida** | Error de reconstrucción + 1/32 · aux | Igual que TopK | Error + λ · L0 | Promedio del error de los prefijos 1,024, 4,096 y 16,384 + 1/32 · aux |
| **Cómo se fija la dispersión** | k exacto por token | k en promedio | Indirecto, con λ | k en promedio |
| **Qué se ajusta** | k | k | λ y el θ inicial (calibrados) | k y los prefijos |

- **aux** (pérdida auxiliar de TopK): los latentes que no se activaron en el último millón de tokens cuentan como
  "muertos". A los 1,280 muertos con puntaje más alto se les pide reconstruir el error que quedó, para revivirlos.
- **L0 de JumpReLU**: contar latentes activos no tiene derivada. Se usa un estimador *straight-through*: el
  gradiente hacia θ se aproxima con un rectángulo de ancho 0.05 alrededor del umbral. λ crece de 0 a su valor en
  los primeros 1,000 pasos. Por eso JumpReLU no cae exactamente en el L0 buscado (quedó en 14, 26 y 51 contra 32,
  64 y 128).
- **Matryoshka** no es otra regla de activación: es la misma de BatchTopK con otra pérdida. El error se calcula
  tres veces, usando solo los primeros 1,024 latentes, luego los primeros 4,096 y luego todos. Así, los primeros
  latentes están obligados a explicar lo más que puedan por sí solos.
- **Gemma Scope 2** es JumpReLU entrenada por Google sobre texto general con Gemma 3 4B-it. Nosotros solo la
  usamos; no la entrenamos.

### Ejemplo de juguete (4 dimensiones, 6 latentes, k = 2)

```
x_s − b_dec            = [ 1.0,  0.2, -0.5,  0.8]
pre = (·) W_enc + b_enc = [ 2.1, -0.3,  0.9,  1.7,  0.1,  0.4]   ← 6 puntajes

TopK (k = 2)       → f = [ 2.1,  0,    0,    1.7,  0,    0  ]   (los 2 mayores)
JumpReLU (θ = 0.5)  → f = [ 2.1,  0,    0.9,  1.7,  0,    0  ]   (los que pasan su umbral)
Matryoshka (prefijo 2 y 6):
  error con f[:2]  = solo el latente 1 reconstruye  → debe ser "lo general"
  error con f[:6]  = latentes 1 y 4               → el 4 agrega el detalle

x̂_s = 2.1 · W_dec[1] + 1.7 · W_dec[4] + b_dec
```

### Las perillas: dónde se puede inventar algo

Cualquier arquitectura nueva cambia una o más de estas piezas. Las cuatro ideas de abajo están en esta tabla.

| Perilla | Hoy | Ejemplos de cambio |
| --- | --- | --- |
| Qué entra | Un token de una capa, sin contexto | Tokens de imagen y texto por separado (idea 1); los 256 parches de un estudio juntos (idea 3); varias capas a la vez (idea 4) |
| La regla de activación | TopK, BatchTopK o umbral | Activación condicionada a otro latente (idea 2); un k distinto por modalidad (idea 1) |
| La estructura del diccionario | Plano, o prefijos anidados | Bloques por modalidad (idea 1); árbol padre-hijo (idea 2) |
| La pérdida | Reconstrucción + dispersión | Términos espaciales (idea 3); reconstruir otras capas (idea 4); alinear con etiquetas o cajas |
| Qué sale | Reconstrucción de la misma capa | Reconstrucción de varias capas (idea 4), o de la salida de un bloque (*transcoder*) |

## Parte 2. Las ideas

## Punto de partida: lo que vimos

| # | Observación (corrida) | Qué sugiere |
| --- | --- | --- |
| 1 | Para borrar "marcapasos" del reporte hay que apagar **16 latentes**; uno solo no basta (corrida 3) | El concepto está repartido entre varios latentes |
| 2 | La absorción aparece en las **palabras del reporte** pero no en los **parches de imagen** (corrida 3) | Imagen y texto se comportan distinto |
| 3 | La reconstrucción es peor en tokens de imagen (EV 0.96 vs 0.98) en todas las SAEs (corridas 1 a 3) | La imagen compite con el texto por el mismo presupuesto de latentes |
| 4 | Los mapas de Matryoshka en la imagen son más **difusos** (4× el azar vs 5–6× de TopK) (corrida 3) | Sus latentes generales no respetan la forma de la lesión |
| 5 | **Encender** un latente en la capa 17 no hace que el modelo invente el hallazgo (corrida 3) | El concepto vive en varias capas, no en una |

Recordatorio de cómo es Matryoshka hoy (la base de las cuatro ideas):

```mermaid
flowchart LR
    x["residual x<br/>(2,560)"] --> enc["encoder"]
    enc --> btk["BatchTopK<br/>(L0 promedio k)"]
    btk --> z["latentes z<br/>(16,384)"]
    z --> p1["primeros 1,024"] --> r1["reconstrucción 1"]
    z --> p2["primeros 4,096"] --> r2["reconstrucción 2"]
    z --> p3["todos 16,384"] --> r3["reconstrucción 3"]
    r1 & r2 & r3 --> loss["pérdida = suma de los 3 errores"]
```

Los primeros latentes tienen que reconstruir solos, así que aprenden lo general ("hay un dispositivo"). Los
últimos solo agregan detalle ("es un marcapasos de doble cámara").

---

## Idea 1. Matryoshka por modalidad

**En una frase:** la imagen y el texto tienen su propio presupuesto de latentes activos y su propia parte del
diccionario, pero comparten un bloque común para lo que es igual en los dos (por ejemplo "derrame").

**Lo que ataca:** las observaciones 2 y 3.

```mermaid
flowchart TB
    tok["token"] --> q{"¿imagen o texto?"}
    q -->|imagen| ki["BatchTopK con k_img<br/>sobre [común + bloque imagen]"]
    q -->|texto| kt["BatchTopK con k_txt<br/>sobre [común + bloque texto]"]
    ki --> z["latentes"]
    kt --> z
    z --> dec["decoder compartido"] --> xh["x̂"]
```

Cómo queda repartido el diccionario de 16,384 latentes:

```
 0            1,024                    8,704                   16,384
 |-- común ----|---- solo imagen ------|------ solo texto ------|
   (prefijo      (los tokens de texto    (los tokens de imagen
   Matryoshka)    no pueden usarlos)      no pueden usarlos)
```

- El bloque común es el primer prefijo de Matryoshka: debe reconstruir solo, para las dos modalidades.
- `k_img` y `k_txt` pueden ser distintos (por ejemplo más latentes para la imagen, que hoy reconstruye peor).

**Qué esperamos ver**

- Mejor EV en tokens de imagen con el mismo L0 promedio.
- Más latentes "multimodales" como el 9742 (derrame en la imagen y en la palabra), concentrados en el bloque común.
- Medible con lo que ya tenemos: `compare_saes.py`, `image_absorption.py`, `token_absorption.py`, `en_es_transfer.py`.

**Riesgo:** que el bloque común se use poco y la SAE se parta en dos SAEs independientes. Se vigila contando
cuántos latentes comunes se activan en ambas modalidades.

**Complejidad:** baja.

- Código: una máscara por modalidad en la regla de activación (`src/sextante/sae/model.py`); el almacén ya sabe qué
  filas son imagen (`is_image`).
- Tiempo: 1–2 días.
- GPU: unos $5, porque se reusan las activaciones guardadas.

---

## Idea 2. Matryoshka jerárquica (padres e hijos)

**En una frase:** un latente "hijo" (marcapasos) solo puede encenderse si su "padre" (dispositivo) está encendido.

**Lo que ataca:** la absorción y la observación 1.

- **Absorción** = el hijo se enciende y el padre se calla. Aquí eso queda prohibido por construcción.
- **Concepto repartido**: en vez de 16 latentes sueltos, un padre con sus hijos. Apagar el padre apaga a toda la familia.

```mermaid
flowchart TB
    P["padre: dispositivo<br/>(prefijo general)"]
    P --> H1["hijo: marcapasos"]
    P --> H2["hijo: sonda nasogástrica"]
    P --> H3["hijo: catéter venoso"]
    H1 --> N1["nieto: doble cámara"]
    H1 --> N2["nieto: cable mal colocado"]
```

Cómo se calcula la activación de un hijo:

```
activación(hijo) = TopK(pre_hijo)  ×  1[ padre activo ]
                                        └── 0 si el padre está apagado
```

- La jerarquía puede **fijarse**: cada latente del segundo prefijo tiene asignado un padre en el primero.
- O puede **aprenderse**: cada hijo elige el padre con el que más coactiva durante el entrenamiento.
- Fijarla es más simple; aprenderla es más interesante como contribución.

**Qué esperamos ver**

- Absorción cerca de 0 en todos los L0, no solo en los que Matryoshka ya logra.
- En la intervención: apagar **un padre** debería bastar para borrar "marcapasos" del reporte (hoy hacen falta 16).
  Esta es la prueba fuerte.
- Árboles de conceptos legibles para un radiólogo (dispositivo → marcapasos → doble cámara).

**Riesgo:** perder algo de reconstrucción por la restricción. También que los padres aprendidos no coincidan con
categorías médicas. Esto último también es un resultado.

**Complejidad:** media.

- Código: la regla de activación y una tabla padre → hijos en `model.py`. Si se aprende, un paso extra cada N
  pasos de entrenamiento.
- Tiempo: 3–5 días.
- GPU: unos $10.

---

## Idea 3. Matryoshka espacial

**En una frase:** se premia que un latente se encienda en **parches vecinos** de la rejilla de 16 × 16, para que
sus mapas tengan la forma de la lesión.

**Lo que ataca:** la observación 4.

Lo que pasa hoy y lo que buscaríamos (`#` = latente encendido):

```
 hoy (difuso)                con vecindad (compacto)
 . # . . . # . .             . . . . . . . .
 . . # . . . . #             . . # # # . . .
 # . . . # . . .             . # # # # . . .
 . . . # . . # .             . . # # . . . .
 . # . . . . . .             . . . . . . . .
```

Pérdida (solo para los tokens de imagen):

```
pérdida = reconstrucción Matryoshka
        + λ · Σ_latentes Σ_parches vecinos | z(parche) − z(vecino) |
          └── "variación total": penaliza encenderse en un parche
              y apagarse en el de al lado
```

**Qué esperamos ver**

- Mejor localización (más concentración en la caja del radiólogo, mejor *pointing*) sin perder detección.
- Mapas que se pueden mostrar a un radiólogo sin explicar mucho.

**Riesgo:** borronear hallazgos chicos (un nódulo ocupa 1–2 parches). λ debe ser pequeño y hay que revisar
hallazgos por tamaño.

**Complejidad:** media.

- Código: el entrenamiento necesita los 256 parches de cada estudio juntos en el mismo lote. Hoy el cargador
  mezcla tokens sueltos, así que hay que cambiar `ActivationLoader`.
- Tiempo: 3–5 días.
- GPU: unos $10.

---

## Idea 4. Crosscoder entre capas

**En una frase:** un solo diccionario lee las capas 9, 17, 22 y 29 a la vez y reconstruye las cuatro. Cada latente
es un concepto **a lo largo de la red**, no en una capa.

**Lo que ataca:** la observación 5. Encender un latente de crosscoder escribe en las cuatro capas a la vez, así que
podría lograr que el modelo invente el hallazgo, cosa que hoy no pasa.

```mermaid
flowchart LR
    L9["capa 9"] --> E["encoder compartido"]
    L17["capa 17"] --> E
    L22["capa 22"] --> E
    L29["capa 29"] --> E
    E --> Z["latentes<br/>(Matryoshka)"]
    Z --> D9["decoder 9"] --> R9["x̂ capa 9"]
    Z --> D17["decoder 17"] --> R17["x̂ capa 17"]
    Z --> D22["decoder 22"] --> R22["x̂ capa 22"]
    Z --> D29["decoder 29"] --> R29["x̂ capa 29"]
```

**Qué esperamos ver**

- Que encender un latente sí induzca el hallazgo en estudios normales (curva dosis-respuesta que hoy sale plana).
- Ver en qué capa "nace" cada concepto: la norma de su decoder en cada capa.

**Riesgo:** costo de memoria (4 × 2,560 de entrada) y que la comparación con las otras SAEs ya no sea justa. Ya
existe trabajo previo de *crosscoders*, así que la novedad tendría que venir del dominio médico y de la
intervención.

**Complejidad:** alta.

- Código: cargador de varias capas alineadas por token, un decoder por capa, y una intervención que edita varias
  capas a la vez. Las activaciones de las cuatro capas ya están guardadas en B2.
- Tiempo: 1–2 semanas.
- GPU: unos $30 o más.

---

## Comparación

| Idea | Observación que ataca | Prueba decisiva | Complejidad | Tiempo | GPU |
| --- | --- | --- | --- | --- | --- |
| 1. Por modalidad | 2, 3 | EV en imagen; latentes compartidos imagen-texto | Baja | 1–2 días | ~$5 |
| 2. Jerárquica | 1 + absorción | Apagar **un padre** borra el hallazgo | Media | 3–5 días | ~$10 |
| 3. Espacial | 4 | Localización y *pointing* con las cajas | Media | 3–5 días | ~$10 |
| 4. Crosscoder | 5 | Encender induce el hallazgo | Alta | 1–2 semanas | ~$30+ |

**Recomendación:** empezar por la **idea 1**, que es barata y rápida y prepara el terreno. La **idea 2** sería la
contribución de tesis: ataca de frente lo que más nos importa (absorción y conceptos repartidos) y tiene una prueba
causal clara con la intervención que ya funciona. Las ideas 3 y 4 quedan como extensiones.

## Trabajo previo

Ninguna de las cuatro ideas es nueva en general: las cuatro tienen algún trabajo previo en modelos de texto o de
visión genéricos. Lo nuevo sería aplicarlas a un modelo médico de visión y lenguaje y evaluarlas con lo que ya
tenemos: cajas de radiólogos, absorción por semilla e intervención sobre el reporte. Revisado el 30 de diciembre de
2026 con los textos completos; el detalle está en [`trabajo_previo.md`](trabajo_previo.md).

| Idea | Trabajo más cercano | Qué hicieron | Qué nos quedaría |
| --- | --- | --- | --- |
| 1. Por modalidad | [LUCID-SAE](https://arxiv.org/abs/2602.07311) (2026); [Cross-modal feature heterogeneity](https://neurips.cc/virtual/2026/poster/153223) (NeurIPS 2026) | Diccionario compartido imagen-texto con capacidad privada por modalidad; el mismo concepto usa latentes distintos según la modalidad | Hacerlo dentro de Matryoshka, en el residual de un VLM médico (no en CLIP), y medir latentes multimodales como el 9742 |
| 2. Jerárquica | [Tree SAE](https://arxiv.org/abs/2605.07922) (2026); [HSAE](https://arxiv.org/abs/2602.11881) (2026) | **Tree SAE ya implementa la compuerta "el hijo solo se activa si el padre está activo"** con pérdida tipo Matryoshka, en GPT-2; sus padres se asignan por capacidad, no por significado. HSAE aprende padres sin compuerta | Padres con significado clínico, compuerta suave (Tree SAE la deja como trabajo futuro) y la prueba causal de apagar **un padre** en el reporte |
| 3. Espacial | [S²AE](https://arxiv.org/abs/2607.08605) (2026, por confirmar) | Penalización de sparsity estructurada que agrupa parches por cercanía espacial y atención | Evaluar la localización contra cajas de radiólogos (PadChest-GR) |
| 4. Crosscoder | [Sparse crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html) (Anthropic, 2024) | Un diccionario que lee y reconstruye varias capas | Probar si así encender un latente sí induce el hallazgo |

En el dominio médico, lo más cercano a nosotros es:

- [Bouzid et al. 2025](https://arxiv.org/abs/2507.12950): Matryoshka-BatchTopK sobre MAIRA-2 (Microsoft), con un latente de marcapasos que al usarlo para *steering* dio resultados mixtos.
- [PSF-Med 2026](https://arxiv.org/abs/2602.21428): Gemma Scope 2 sobre MedGemma 4B, capa 17, con ablación de latentes sobre respuestas sí/no.

Cualquier paper tiene que citarlos y explicar en qué se distingue.

**Recomendación con esto en cuenta:** la **idea 2** sigue siendo la mejor apuesta, pero como extensión de Tree SAE,
no como algo nuevo: padres clínicos, compuerta suave y la prueba de que apagar un padre borra el hallazgo del reporte
de un modelo médico. Esa prueba es nuestra porque ya tenemos la intervención funcionando. La **idea 1** sirve como experimento rápido, pero su novedad sola
es baja frente a LUCID-SAE.
