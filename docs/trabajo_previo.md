# Trabajo previo: lectura completa de los papers más cercanos

Leídos en texto completo (arXiv, MICCAI) el 30 de diciembre de 2026. Ninguno mide absorción en un modelo médico,
varía semillas en SAEs de TopK o JumpReLU, ni prueba un segundo idioma. Dos papers obligan a acotar lo que decimos:
PSF-Med (mismo modelo, misma capa) y Tree SAE (la activación padre → hijo ya existe).

## Papers médicos

| Paper | Qué hicieron | Qué nos cruza | Qué no hicieron |
| --- | --- | --- | --- |
| [Bouzid et al. 2025](https://arxiv.org/abs/2507.12950) (MAIRA-2, Microsoft; workshop ICML 2025) | Matryoshka-BatchTopK, k = 256, 16k latentes, capa 15 de 32, MIMIC-CXR. Solo usan el último token de imagen. *Steering* sumando la dirección del decoder con α = ±10 en todas las posiciones | **Marcapasos.** Restar un latente de marcapasos no lo quitó del reporte, igual que nuestro "un latente no basta". Sumar otro sí insertó "dual-lead pacemaker", pero con cambios colaterales; nosotros, fijando la activación en la imagen, no lo inducimos | Absorción, semillas, parches de imagen, cajas, otro idioma. Dicen que Matryoshka reconstruye mejor sin dar números; los prefijos quedaron invertidos por error (lo admiten) |
| [PSF-Med 2026](https://arxiv.org/abs/2602.21428) | Gemma Scope 2 (JumpReLU 16k) en **MedGemma 4B, capa 17**, sobre preguntas sí/no. Apagar el latente 3818 recupera 45 % del margen; un latente de control no hace nada | **Mismo modelo, capa y SAE de referencia.** No podemos decir que somos los primeros en intervenir MedGemma con SAEs | No entrenan SAEs, no comparan arquitecturas, ni generan reportes. Tiene inconsistencias internas (dicen que MedGemma es Gemma 2) |
| [Goetze et al., MICCAI 2026](https://papers.miccai.org/miccai-2026/0977-Paper1037.html) | TopK (2,000 latentes, k = 10) sobre los parches de **MedSigLIP**, el encoder de visión de MedGemma. *Pointing game* en VinDr-CXR y NIH | Lo más cercano a nuestra parte espacial | Una sola SAE, sin absorción ni semillas. Usan el encoder de visión, no el residual del LLM |
| [Nooralahzadeh et al. 2026](https://arxiv.org/abs/2605.24977) (AACL 2026) | TopK 32k, k = 64, en RadVLM, LLaVA-Rad y CheXOne. Apagan latentes dañinos y refuerzan útiles: GREEN +5 a +17 %. Probado sin reentrenar en IU-Xray | Intervención con SAEs sobre reportes de tórax. Reportan 77–85 % de latentes muertos con TopK | Absorción, semillas, parches, otro idioma, prueba por hallazgo |

## Papers de arquitectura

| Paper | Qué hicieron | Para nuestras ideas |
| --- | --- | --- |
| [Tree SAE](https://arxiv.org/abs/2605.07922) (2026, [código](https://github.com/tue147/tree-sae)) | **Activación con compuerta**: `f_hijo = f_hijo · 1[padre activo]`, recursiva, con pérdida acumulada al estilo Matryoshka y k por nivel. Los padres se asignan por capacidad, no por significado. GPT-2, capa 5 | **La idea 2 tal cual ya existe en texto.** Lo que nos quedaría: padres con significado clínico (ontología o coactivación), compuerta suave (ellos la proponen como trabajo futuro), y la prueba causal de apagar un padre en el reporte |
| [HSAE, "From Atoms to Trees"](https://arxiv.org/abs/2602.11881) (2026) | Una SAE por nivel (2k → 16k) con vínculos padre-hijo aprendidos cada 5,000 pasos, **sin compuerta**. Reduce absorción en Gemma 2 2B. Un árbol fijo funciona peor que uno aprendido | Métricas que podemos tomar: P(padre \| hijo), P(hijo \| padre) |
| [LUCID-SAE](https://arxiv.org/abs/2602.07311) (2026) | Diccionario compartido + privado por modalidad, pero en **SigLIP** (dos encoders separados), con alineación por transporte óptimo | La idea 1 en un **solo residual de un LLM**, con k distinto por modalidad, no está hecha. Sus métricas contra cajas (point@1, IoU) sirven para PadChest-GR |
| [Ngo & Nguyen](https://arxiv.org/abs/2612.21282) (NeurIPS 2026, [código](https://github.com/qdng0/matryoshka-transcoders)) | En *transcoders* (no SAEs), Matryoshka **pierde** su ventaja en absorción. Tres semillas solo para Matryoshka vs BatchTopK; el orden de los datos pesa tanto como la inicialización | Hay que citarlo en lo de semillas. Lo nuestro (TopK y JumpReLU en SAEs de un VLM, de 2 % a 24 %) no está hecho. Conviene variar también el orden de los datos |
| [Matryoshka SAEs](https://arxiv.org/abs/2503.17547) (Bussmann et al. 2025) | Absorción 0.05 vs 0.49 (BatchTopK) a L0 40, Gemma 2 2B. **Sin semillas** | Nuestro resultado de 3 semillas confirma el suyo en otro dominio |

## Qué sigue siendo nuestro

1. **Variación por semilla de la absorción** en TopK y JumpReLU frente a Matryoshka, en un VLM médico. Ngo & Nguyen
   solo lo midieron en *transcoders*, comparando Matryoshka con BatchTopK.
2. **Absorción en parches de imagen con cajas de radiólogos.** Nadie la mide; Goetze solo localiza.
3. **Transferencia inglés → español** en un modelo médico.
4. **Borrar un hallazgo concreto del reporte generado** y la comparación de 1 latente contra 16. PSF-Med intervino
   MedGemma, pero en respuestas sí/no.
5. Para una arquitectura nueva:
   - padres clínicos con compuerta suave y la prueba causal (ampliando Tree SAE);
   - Matryoshka por modalidad en el residual de un LLM;
   - regularización espacial de parches.

## Pendientes que salieron de la lectura

- **Revisar nuestro Gemma Scope.** PSF-Med reporta 99.5 % de varianza explicada para la misma SAE, capa 17 de
  MedGemma. Nosotros medimos 72–82 %. Revisamos el código: nuestro `llm.17` es la salida del bloque 17, igual que el
  punto de lectura de Gemma Scope. La diferencia puede venir de:
  - cómo calculan la varianza (respecto a la media o no);
  - que ellos usan solo texto y nosotros incluimos imagen;
  - un error nuestro.

  Prueba barata (unos $1 de GPU): medir Gemma Scope sobre texto simple en Gemma 3 4B-it (para el que se entrenó) y
  en MedGemma, con nuestro mismo código.
- **Probar el *steering* como Bouzid:** sumar la dirección del decoder en todas las posiciones, en lugar de fijar la
  activación solo en la imagen. Así sabremos si "encender no induce el hallazgo" depende del método.
- **Variar el orden de los datos** además de la semilla, como Ngo & Nguyen.
