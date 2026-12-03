# Esperimenti per il report

Esegui le configurazioni nell'ordine numerico. Ogni run crea una cartella
`results/<timestamp>_<nome_esperimento>` con lo stesso prefisso, che i notebook
usano per filtrare i dati.

| Ordine | Configurazione | Piano | Grafici principali |
|---|---|---:|---|
| 00 | `00_gset_algorithm_comparison.yaml` | 50 run | Confronto algoritmi sulla stessa G1/G2: qualità, curva qualità-tempo, tempo al target se configurato, tempo, memoria, CPU, energia disponibile e struttura Gset. |
| 01 | `01_graph_scalability.yaml` | 25 run | Vertici vs tempo/memoria, archi vs eventi sinaptici assoluti e normalizzati. |
| 02 | `02_snn_density_activity.yaml` | 25 run | Densità ER vs attività SNN, eventi per arco/aggiornamento, grado medio/distribuzione e componenti connesse. |
| 03 | `03_gset_density_activity.yaml` | 15 run | Attività e struttura su G11/G14/G1. È un confronto esplorativo tra istanze Gset diverse, non un effetto causale della sola densità. |
| 04 | `04_snn_quality_budget.yaml` | 15 run | Qualità finale per 100/500/1000 time step; progressione temporale SNN per ciascun budget. |
| 05 | `05_gset_structure_comparison.yaml` | 125 run | Confronto dei cinque algoritmi su G1, G2, G11, G14 e G22: qualità, qualità-tempo, tempo, memoria, CPU e struttura. G1/G2 sono densi; G11/G14 più sparsi; G22 aggiunge la scala da 2.000 vertici. |
| 06 | `06_gset_quality_time_target.yaml` | 125 run | Curve anytime qualità-tempo e tempo per raggiungere il target empirico, con attività registrata a ogni nuovo incumbent. |

Ogni esperimento usa cinque ripetizioni. I limiti massimi configurati implicano
fino a circa **11 ore e 25 minuti** per l'intera sequenza 00--06; molti run
possono terminare prima del limite. Il solo esperimento 06 ha un limite
teorico complessivo di 4 ore e 10 minuti. Per una prova breve, modifica `repetitions`, le
istanze o `time_limit_seconds`, poi esegui prima `validate` e `plan`.

## Run in sequenza

Da PowerShell nella radice del progetto:

```powershell
Set-Location C:\Users\lucap\Desktop\neuro-inspired-maxcut
$pythonExe = ".\.venv\Scripts\python.exe"

$experiments = @(
  "00_gset_algorithm_comparison",
  "01_graph_scalability",
  "02_snn_density_activity",
  "03_gset_density_activity",
  "04_snn_quality_budget",
  "05_gset_structure_comparison",
  "06_gset_quality_time_target"
)

foreach ($name in $experiments) {
  $config = "configs\paper_experiments\$name.yaml"
  & $pythonExe -m cli validate --config $config
  if ($LASTEXITCODE -ne 0) { break }
  & $pythonExe -m cli plan --config $config
  if ($LASTEXITCODE -ne 0) { break }
  & $pythonExe -m cli run --config $config
  if ($LASTEXITCODE -ne 0) { break }
}
```

Puoi anche avviare una singola fase sostituendo il ciclo con, per esempio:

```powershell
.\.venv\Scripts\python.exe -m cli run --config configs\paper_experiments\00_gset_algorithm_comparison.yaml
```

## Notebook da aprire

- `00`: `notebooks/confronto_algoritmi_gset.ipynb`; il filtro predefinito è
  `00_gset_algorithm_comparison`. Seleziona G1 o G2 con `GSET_INSTANCE`.
- `01`: `notebooks/experiment_1_scalability.ipynb`.
- `02`: `notebooks/experiment_2_activity_vs_density.ipynb`; il filtro
  predefinito usa `02_snn_density_activity`.
- `03`: usa lo stesso notebook di Experiment 2 e imposta
  `EXPERIMENT_NAME_FILTER = '03_gset_density_activity'`,
  `NODE_COUNT_FILTER = 800` e `GRAPH_TYPE_FILTER = 'gset'`.
- `04`: nella sezione Experiment 3 di
  `notebooks/experiment_1_scalability.ipynb`, imposta
  `BUDGET_FIELD = 'algorithm_params.time_steps'`.
- `05`: apri `notebooks/confronto_algoritmi_gset.ipynb` e imposta
  `EXPERIMENT_NAME_FILTER = '05_gset_structure_comparison'` e
  `GSET_INSTANCE = None`. Il notebook analizza tutte le cinque istanze e crea
  grafici per istanza e una sintesi media tra istanze (macro-media, con ogni
  Gset pesato allo stesso modo). Per approfondire un grafo, imposta
  `GSET_INSTANCE = 'G1'`, `'G2'`, `'G11'`, `'G14'` o `'G22'` e riesegui.
  I grafici includono qualità, curva qualità-tempo, tempo, memoria, CPU e
  metriche strutturali.
  Per spike, firing rate ed eventi sinaptici specifici SNN, usa anche
  `notebooks/experiment_2_activity_vs_density.ipynb` con lo stesso filtro
  esperimento, `GRAPH_TYPE_FILTER = 'gset'` e `NODE_COUNT_FILTER = None`;
  imposta `ACTIVITY_GRAPH_ID` su uno dei cinque Gset per la traccia temporale.
- `06`: esegui `notebooks/confronto_algoritmi_gset.ipynb` con
  `EXPERIMENT_NAME_FILTER = '06_gset_quality_time_target'` e
  `GSET_INSTANCE = None`. Il notebook produce le curve qualità-tempo per
  istanza, i riepiloghi e i grafici del tempo al target. I target configurati
  sono i migliori cut trovati nel macro-run 05, quindi sono soglie empiriche
  di confronto e non ottimi certificati. I run registrano la storia degli
  incumbent; non è possibile ricostruire queste curve dai soli risultati
  finali del run 05.

Il nuovo esperimento esegue cinque algoritmi, su backend CPU e con cinque seed
per istanza (125 run totali). Tutti condividono il limite di 120 s per run e le
stesse istanze: il confronto è quindi diretto entro ciascun grafo. La sintesi
complessiva nel notebook usa una macro-media delle cinque istanze: per qualità
usa la cut fraction normalizzata, mentre le metriche di costo aggregate vanno
interpretate insieme ai grafici per singolo grafo, perché le dimensioni
differiscono. Il confronto tra istanze Gset è esplorativo: oltre alla densità
cambiano anche altre proprietà strutturali.

Le configurazioni 00 e 06 salvano la storia degli incumbent (`capture_progress`)
per la curva qualità-tempo. Le configurazioni 00 e 04 non impostano riferimenti
`best_known_cut` o `target_cut`: aggiungi valori verificati prima del run se
vuoi rapporti di approssimazione e tempo/probabilità al target.
