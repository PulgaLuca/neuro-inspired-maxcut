# Infrastruttura Gset e formulazione Max-Cut

Prima tranche del refactoring: caricamento delle istanze Gset, obiettivo
Max-Cut, conversione QUBO e verifica esaustiva su grafi piccoli.

## Modifiche

- Rifattorizzato `src/graphs/gset.py`: parsing dell'intestazione, validazione
  degli archi e costruzione del grafo sono separati in helper con responsabilità
  circoscritte. Il caricamento continua a produrre matrici sparse CSR e conserva
  il supporto ai pesi con segno.
- Rifattorizzato `src/problems/maxcut.py`: normalizzazione e validazione
  dell'adiacenza sono esplicite; `evaluate` calcola il peso degli archi tagliati
  per soluzioni spin in `{-1, +1}`.
- Aggiunto `MaxCutProblem.to_qubo()`. Per variabili binarie
  `x = (1-s)/2`, restituisce una matrice `Q` tale che
  `x.T @ Q @ x == -evaluate(s)`. Quindi la minimizzazione del QUBO equivale
  alla massimizzazione del taglio. La rappresentazione densa o sparsa viene
  mantenuta.
- Aggiunti test per G1 incluso nel repository, parsing di una piccola istanza,
  rifiuto di archi duplicati, equivalenza QUBO per tutte le assegnazioni di un
  grafo a tre vertici e confronto dell'algoritmo esatto con enumerazione
  indipendente su un grafo a quattro vertici.

## Verifica

Eseguiti `pytest -q tests/test_gset_infrastructure.py` (6 test passati) e la
suite completa (44 test passati). Per la suite completa, la cache temporanea
di CuPy è stata indirizzata a `%TEMP%`, poiché il profilo utente non è
scrivibile nell'ambiente di esecuzione; CUDA non è disponibile e CuPy ha
emesso un avviso di rilevamento.
