# Per ogni Esperimento

NON dovete preparare una consegna completa separata per ogni esperimento.

La cosa corretta è produrre una consegna Track A unica, che documenti tutti gli esperimenti tentati e scelga poi una modifica principale.

Per ogni run, inclusi pilot e risultati negativi, dovreste conservare:

- nome della run;
- proposal e ipotesi;
- comando esatto;
- seed;
- codice/revisione utilizzata;
- dataset e relativi hash;
- token consumati;
- GPU-hours;
- eventuali interruzioni o resume;
- validation CE ottenuta;
- peak VRAM e throughput;
- stato: miglioramento, peggioramento, risultato inconclusivo o run fallita;
- decisione successiva.

Questi dati vanno riassunti nell’experiment ledger e nel report. I risultati negativi non vanno eliminati: la traccia li considera evidenza valida.

I pilot non richiedono necessariamente checkpoint finale, benchmark completi o una valutazione da 3B token. Servono per dimostrare stabilità, correttezza, memoria, assenza di NaN e validità dell’idea.

# Per la Modifica Principale

Per la variante finale selezionata servono obbligatoriamente:

- il checkpoint finale a esattamente 2.999.910.400 token;
- il suo SHA256;
- comando di caricamento e valutazione;
- validation CE full-vocabulary verificata;
- benchmark zero-shot completi: HellaSwag, PIQA, ARC-Easy e ARC-Challenge;
- curve di training;
- report completo dei parametri e dei costi;
- correctness check specifico;
- confronto con un control matched;
- almeno un’ablation significativa, se prevista dalla proposta.

Per Track A la valutazione primaria non è la training loss né la sampled-softmax loss: è la full-vocabulary next-token CE sul validation set congelato.

# Report Finale

Un unico report dovrebbe includere:

1. domanda e ipotesi della Track A;
2. descrizione del control;
3. tabella comparativa di tutte le varianti;
4. curve validation CE vs token consumati;
5. parametri totali/trainable/active/auxiliary;
6. token budget e schedule;
7. dataset, tokenizer e hash;
8. seed, GPU, ambiente e costi;
9. correctness check;
10. interpretazione dei risultati;
11. analisi dei fallimenti e delle limitazioni;
12. riferimenti alle tecniche utilizzate.

## Tabella

La tabella dovrebbe includere almeno:

| Run | Modifica | Token | Final CE | Δ rispetto al control | Parametri | GPU-hours | Decisione |
|---|---|---|---|---|---|---|---|
| Control | baseline | ... | ... | 0 | ... | ... | riferimento |
| SwiGLU | FFN gated | ... | ... | ... | ... | ... | ... |
| Cosine | cooldown cosine | ... | ... | ... | ... | ... | ... |
| Sqrt | cooldown sqrt | ... | ... | ... | ... | ... | ... |
| PLE scale | scaling PLE | ... | ... | ... | ... | ... | ... |
| Full softmax | loss schedule | ... | ... | ... | ... | ... | ... |

# Control, Candidate e Ablation

Nel vostro caso la struttura più chiara sarebbe:

- `ple_scale_none`: control per la famiglia PLE;
- `ple_scale_d_model`: candidate PLE;
- `swiglu_d2048`: candidate FFN;
- `full_softmax`: candidate optimizer/loss;
- `cooldown_cosine` e `cooldown_sqrt`: candidate schedule;
- eventuale variante risultata migliore: modifica principale finale;
- eventuali varianti vicine: ablation o exploratory comparisons.

Attenzione: se scegliete la migliore run guardando soltanto la CE, la selezione va dichiarata come screening esplorativo. Per sostenere una conclusione forte dovete poi confrontare la vincitrice con un control matched sullo stesso corpus, seed e protocollo.
