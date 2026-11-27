# Benchmark Gset estendibile

## Selezione delle combinazioni

Un esperimento è descritto da un file YAML. `graphs` seleziona le istanze,
`algorithms` gli algoritmi e `backends` gli hardware/provider: il planner genera
il prodotto cartesiano delle selezioni e delle ripetizioni. Per confrontare
solver sulla stessa CPU si imposta `backends: [{name: cpu, params: {}}]`.
Grafi, algoritmi e backend possono essere aggiunti o rimossi senza cambiare la
logica del runner; le combinazioni non supportate vengono registrate come run
falliti con la ragione.

`execution.time_limit_seconds` è il limite di tempo comune per ogni run.
`execution.budget_mode: wall_clock` lo dichiara nel record. I limiti specifici
degli algoritmi restano configurabili e sono registrati con i parametri della
run. I contatori nativi sono mantenuti con la propria unità: uno sweep, una
proposta di spin e una valutazione di soluzione non sono quantità equivalenti.
Lo stesso seed base, grafo e numero di ripetizione producono un seed accoppiato
condiviso fra algoritmi e backend.

## Valori di riferimento

Inserire in `benchmark.references` i valori verificati per ciascun ID Gset:

```yaml
benchmark:
  references:
    G1: {}
```

Aggiungere a `G1` i campi `best_known_cut` e `target_cut` usando valori
verificati. Per grafi generati si usa l'ID prodotto dal runner, ad esempio
`er_heuristics_n100`.
Se un riferimento o una soglia manca, le metriche che lo richiedono sono
salvate come vuote e non vengono stimate.

## Dati prodotti

Ogni esperimento contiene:

- `runs/run_*/result.json`: record completo e metadati del singolo run.
- `results.jsonl`: record grezzi append-only, uno per run.
- `summary.csv`: tabella per-run con colonne scalari e metadati appiattiti.
- `aggregates.csv` e `aggregates.json`: riepiloghi per grafo, algoritmo e
  backend.

Gli aggregati includono anche durata media/mediana e varianza del runtime,
conteggi dei run completati/terminati per tempo e frequenza di convergenza sui
solver per cui la convergenza è definita.

## Prestazioni computazionali

Ogni run registra runtime wall-clock (`runtime_seconds` e
`wall_clock_seconds`) e tempo CPU del processo per la chiamata al solver; il
tempo non include caricamento del grafo o scrittura dei risultati. Registra
inoltre picco RAM residente campionato, utilizzo CPU medio derivato dal rapporto
tra tempo CPU e wall-clock, throughput di lavoro (`work_units_per_second`) e,
quando il solver espone il conteggio, iterazioni al secondo. La percentuale CPU
è riferita a un core e può superare 100 su processi multi-thread. Le unità di
lavoro sono specifiche dell'algoritmo e restano associate al valore:
valutazioni di flip, proposte di spin e aggiornamenti neuronali non sono
intercambiabili. Il picco RAM usa un campione ogni 20 ms, quindi può non
rilevare picchi più brevi. Su GPU tempo e utilizzo CPU misurano il processo
host, non l'attività del dispositivo.

`n_nodes` e `density` sono salvati per run e negli aggregati. Per grafi Gset la
density è calcolata come `2 * numero_archi / (n * (n - 1))`. I CSV possono
quindi essere usati per tracciare runtime, memoria e throughput in funzione
della dimensione o densità, anche quando ogni configurazione usa un ID di
grafo distinto.

## Consumo energetico

Il framework legge i contatori hardware quando sono disponibili. Su Linux usa
le zone CPU package RAPL esposte da `/sys/class/powercap` e registra
`cpu_package_energy_joules`; il delta misurato durante la chiamata al solver è
anche `total_execution_energy_joules`. Da joule e runtime calcola la potenza
media (`average_power_watts`). Per processi GPU viene usato il contatore NVML
del dispositivo, con `energy_scope: gpu_device`, così il consumo GPU non viene
confuso con quello del package CPU.

L'energia per iterazione è calcolata solo se i metadati dell'algoritmo
espongono un conteggio (`energy_per_iteration_joules`), e il record riporta
`energy_iteration_unit` per rendere esplicito il denominatore. L'energia per
soluzione (`energy_per_solution_joules`) è il joule misurato diviso per le
soluzioni restituite dal run; il framework attualmente restituisce una
soluzione per run. Gli aggregati riportano le medie e il numero di run con
misura energetica valida.

La misura RAPL è disponibile con il provider Linux powercap e permessi di
lettura dei contatori. Su Windows nativo questi campi risultano
`unavailable`: nessun valore viene stimato dal consumo nominale o dalla
potenza istantanea. In WSL dipende dall'esposizione dei contatori da parte del
kernel e dell'hardware. RAPL misura l'energia del package durante il solver,
che include componenti CPU package oltre al solo processo; non va interpretata
come consumo isolato dell'applicazione. Se il provider non è accessibile, ogni
run conserva stato, metodo e motivo dell'indisponibilità.

Per ricostruire gli aggregati dopo una run interrotta o dopo aver aggiunto una
nuova metrica, eseguire `neuro-inspired-maxcut summarize <cartella-esperimento>`.
I dati grezzi JSONL sono la sorgente canonica per questa rigenerazione.

I record per-run includono taglio, frazione del peso totale (per peso totale
positivo), rapporto sul best-known, target, tempo al primo target osservato,
esito del target, unità di lavoro, convergenza e limite temporale. Le
aggregazioni riportano miglior e medio taglio, varianza tra run, rapporti di
qualità, probabilità di successo, tempo medio/mediano al target e convergenza.
Il tempo al target è condizionato ai run che lo raggiungono; i mancati
raggiungimenti restano rappresentati da `target_reached=false` e tempo nullo.
Le unità di convergenza restano indicate esplicitamente.

## Estendere il catalogo delle metriche

I calcolatori si registrano in `metrics.benchmark.DEFAULT_BENCHMARK_METRICS`:

```python
def memory_metric(record):
    return {"peak_memory_bytes": record.get("metadata", {}).get("peak_memory_bytes")}

DEFAULT_BENCHMARK_METRICS.register_run_metric("memory", memory_metric)
```

Una metrica aggregata riceve tutte le righe del gruppo:

```python
def median_peak_memory(rows):
    values = [row["peak_memory_bytes"] for row in rows
              if row.get("peak_memory_bytes") is not None]
    return float(np.median(values)) if values else None

DEFAULT_BENCHMARK_METRICS.register_aggregate_metric(
    "median_peak_memory_bytes", median_peak_memory
)
```

Le metriche devono produrre valori scalari serializzabili. Il JSON conserva i
metadati strutturati originali; le colonne CSV appiattiscono i metadati e
codificano liste o oggetti come JSON.

## Metriche non equivalenti

La `variance` è la varianza di popolazione dei tagli osservati nelle ripetizioni
del gruppo. `success_probability` è il numero di run che raggiunge `target_cut`
diviso il numero di tentativi con quella soglia configurata, inclusi i run
falliti come insuccessi. `time_to_target_seconds` viene misurato al primo evento
di incumbent che raggiunge la soglia; per solver GPU che aggregano repliche è
osservato ai checkpoint del solver. La convergenza è disponibile solo quando
il solver definisce e dichiara una condizione di convergenza. `work_units` è
sempre accompagnato da `work_unit`.
