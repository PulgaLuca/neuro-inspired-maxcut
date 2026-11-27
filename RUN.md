## 1. Attivare l’ambiente del progetto

Apri PowerShell nella cartella:

```powershell
Set-Location C:\Users\lucap\Desktop\neuro-inspired-maxcut
```

Se l’ambiente virtuale `.venv` esiste già:

```powershell
.\.venv\Scripts\Activate.ps1
python --version
```

Il progetto richiede Python **>= 3.11 e < 3.15**. Se PowerShell blocca l’attivazione, puoi usare direttamente `.\.venv\Scripts\python.exe` nei comandi sotto, senza attivare l’ambiente.

Se `.venv` non esiste, crealo e installa il progetto:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Sostituisci `3.12` con una versione installata sul PC che rispetta i requisiti del progetto. Per vedere le versioni disponibili:

```powershell
py -0p
```

## 2. Avviare e controllare l’applicativo

L’applicativo è una CLI: non apre una finestra grafica. Puoi vedere i comandi disponibili con:

```powershell
neuro-inspired-maxcut --help
```

Se il comando non viene trovato, verifica che `.venv` sia attivo; in alternativa usa:

```powershell
python -m cli --help
```

I comandi principali sono:

- `validate`: controlla la configurazione YAML;
- `plan`: mostra i run che verranno eseguiti;
- `run`: avvia il benchmark;
- `summarize`: rigenera gli aggregati da un esperimento già salvato.

## 3. Eseguire i test

Dalla cartella principale del progetto:

```powershell
python -m pytest -q
```

Per eseguire solo i test della pipeline e delle metriche di benchmark:

```powershell
python -m pytest -q tests\test_benchmark_metrics.py tests\test_benchmark_pipeline.py tests\test_benchmark_progress.py
```

Nel mio controllo, la suite completa ha riportato **66 test passati**. Potresti vedere un avviso relativo a `CUDA_PATH` di CuPy: per i test CPU, da solo, non indica un errore.

## 4. Fare una prova rapida su CPU

Il file `configs\benchmark_heuristics_cpu.yaml` è già un esempio su un grafo sintetico. Esegui prima controllo e anteprima:

```powershell
neuro-inspired-maxcut validate --config configs\benchmark_heuristics_cpu.yaml
neuro-inspired-maxcut plan --config configs\benchmark_heuristics_cpu.yaml
```

Poi, quando vuoi avviare i run:

```powershell
neuro-inspired-maxcut run --config configs\benchmark_heuristics_cpu.yaml
```

Questo esempio usa un grafo Erdős–Rényi con 100 nodi, quattro algoritmi CPU e cinque ripetizioni; con il limite configurato può richiedere più tempo della prova Gset ridotta qui sotto. I risultati finiscono in una nuova cartella sotto `results`.

## 5. Configurare un piccolo confronto Gset

Crea una copia di `configs\benchmark_gset_comparison.yaml`, così mantieni l’esempio originale:

```powershell
Copy-Item configs\benchmark_gset_comparison.yaml configs\my_gset_trial.yaml
notepad configs\my_gset_trial.yaml
```

Per una prova iniziale breve, puoi usare una configurazione come questa:

```yaml
experiment:
  name: "gset_smoke_test"
  seed: 99
  repetitions: 2
  output:
    root: "results"
    save_graph_image: false
    save_solution: true
    save_logs: true

execution:
  budget_mode: "wall_clock"
  time_limit_seconds: 10
  fail_fast: false

benchmark:
  references: {}

graphs:
  - name: "gset"
    type: "gset"
    instances: ["G1"]

algorithms:
  - name: "local_search"
    params:
      max_iterations: 10000
  - name: "simulated_annealing"
    params:
      steps: 100000
      initial_temperature: 10.0
      final_temperature: 0.01

backends:
  - name: "cpu"
    params: {}
```

Il planner produrrà due algoritmi × un grafo × due ripetizioni = **4 run**. Prima validala e guarda il piano:

```powershell
neuro-inspired-maxcut validate --config configs\my_gset_trial.yaml
neuro-inspired-maxcut plan --config configs\my_gset_trial.yaml
```

Se il piano è corretto, avvia:

```powershell
neuro-inspired-maxcut run --config configs\my_gset_trial.yaml
```

Il limite `time_limit_seconds` si applica a ogni run. I parametri dell’algoritmo, come `steps` e `max_iterations`, sono limiti aggiuntivi del solver.

## 6. Cambiare grafi, algoritmi e backend

Nel YAML puoi modificare separatamente:

- `graphs`: istanze Gset, oppure grafi sintetici e relative dimensioni;
- `algorithms`: uno o più solver, con parametri specifici;
- `backends`: `cpu`, `gpu` o un provider neuromorfico quando sarà disponibile.

Il planner costruisce tutte le combinazioni tra grafi, algoritmi, backend e ripetizioni. Non tutte le coppie algoritmo/backend sono supportate: il comando `plan` segnala quelle incompatibili. In particolare, `gpu` richiede un ambiente CUDA compatibile e le implementazioni disponibili sono limitate ad alcuni algoritmi. Le implementazioni neuromorfiche reali non sono attualmente disponibili.

Per esempio, per confrontare CPU e GPU con gli algoritmi che le supportano, puoi configurare:

```yaml
algorithms:
  - name: "local_search"
    params:
      max_iterations: 10000
  - name: "simulated_annealing"
    params:
      steps: 100000

backends:
  - name: "cpu"
    params: {}
  - name: "gpu"
    params: {}
```

Controlla sempre `plan` prima di avviare l’esperimento, soprattutto quando aggiungi un backend.

## 7. Riferimenti Gset e file dei risultati

Se conosci valori di riferimento verificati per un’istanza, aggiungili sotto `benchmark.references`:

```yaml
benchmark:
  capture_progress: true
  references:
    G1:
      best_known_cut: 11624
      target_cut: 11620
```

I numeri sono solo un esempio di formato: inserisci valori verificati per il benchmark che stai usando. Se mancano, rapporto di approssimazione e metriche di successo rispetto al target restano vuoti. `benchmark.capture_progress: true` salva gli incumbent con tempo e lavoro svolto per tracciare la curva qualità-tempo; aumenta la dimensione dei risultati e introduce il costo minimo della raccolta eventi nel tempo misurato.

Ogni esperimento salva i risultati sotto una nuova cartella in `results`, tra cui:

- `results.jsonl`: record grezzi dei run;
- `summary.csv`: una riga per run;
- `aggregates.csv` e `aggregates.json`: metriche aggregate;
- `runs\run_...\result.json`: dettaglio di ciascuna esecuzione.

Per ricostruire le tabelle aggregate:

```powershell
neuro-inspired-maxcut summarize "results\NOME_CARTELLA_ESPERIMENTO"
```

La cartella esatta viene mostrata al termine del comando `run`.
