# Scaletta per un’esposizione di 8 minuti

**Domanda guida.** A parità di dati, token e parametri, MiniPLE può imparare meglio aumentando soltanto il learning rate di AdamW? Dedica circa quattro minuti all’implementazione, al risultato e al confronto con Muon. [Report del progetto](report/main.pdf)

## 1. Obiettivo del progetto · 0:00–0:45

- Inquadra il **Track A, Quality at Equal Tokens**. L’obiettivo è ottenere una cross-entropy di validazione più bassa dopo lo stesso numero di token di addestramento.
- Presenta MiniPLE in una frase. È un modello linguistico decoder-only da **146,5 milioni di parametri**, addestrato da zero per **2.999.910.400 target**.
- Spiega la metrica in termini semplici. La cross-entropy misura quanto il modello assegna probabilità al token corretto. Si calcola sull’intero vocabolario, su un insieme di validazione fisso. **Più bassa è, meglio è.**

## 2. Come avete costruito il confronto · 0:45–1:35

- Spiega perché avete addestrato un **controllo sullo stesso corpus ricostruito**. La baseline storica usava porzioni diverse del corpus, quindi il controllo interno è il riferimento per misurare l’effetto della modifica.
- Per il confronto principale, indica le condizioni comuni. Stessa architettura, stesso seed `1337`, stessi dati e ordine dei dati, stesso budget, stesso protocollo di valutazione e una **H100 per run su Modal**.
- Anticipa il criterio deciso nella proposta. Una riduzione di almeno **0,010 nat** rispetto al controllo era la soglia di rilevanza pratica.

## 3. Implementazione scelta, AdamW ×4 · 1:35–3:15

- Spiega la divisione dei parametri. **AdamW** aggiorna gli embedding dei token, i *Per-Layer Embeddings* (PLE), i coefficienti delle normalizzazioni e gli *attention sinks*. **Muon** aggiorna le principali matrici interne del Transformer.
- Descrivi l’intervento. Il picco di AdamW passa da **0,0006 a 0,0024**. Il picco di Muon resta **0,0008**. L’ipotesi era che, entro l’orizzonte di 3 miliardi di token, passi più ampi aiutassero il gruppo AdamW a imparare meglio.
- Chiarisci cosa significa *picco*. Entrambi i gruppi seguono le stesse fasi di **warmup, plateau e cooldown lineare**. La modifica scala il learning rate del gruppo AdamW lungo la stessa curva.
- Per collegare il metodo al codice, mostra i due argomenti `--lr 2.4e-3 --muon-lr 8e-4` e spiega a quale gruppo arriva ciascuno. Puoi accompagnarli con uno schema a due rami. [Configurazione nel trainer](../train.py) · [Gruppi dell’ottimizzatore](../muon.py)

## 4. Risultato principale e lettura del grafico · 3:15–4:40

- Usa il **grafico di validazione a pagina 2 del report**. Presenta prima gli assi, con i token sull’asse orizzontale e la cross-entropy di validazione sull’asse verticale. Poi porta l’attenzione sullo zoom del cooldown. [Grafico di validazione](figures/validation_ce.png)
- Confronta gli endpoint. Il **controllo chiude a 3,008139**, mentre **AdamW ×4 chiude a 2,989155**. Il miglioramento è di **0,018984 nat**, sopra la soglia fissata di 0,010.
- Evidenzia che AdamW ×4 ha avuto una CE più bassa del controllo in **tutti i 74 punti di valutazione**. Al termine, entrambi avevano elaborato lo stesso numero di target e avevano **146.496.016 parametri**.

## 5. Ablation su Muon · 4:40–5:40

- Metti a confronto le tre configurazioni principali. **Controllo** con AdamW ×1 e Muon ×1, **configurazione scelta** con AdamW ×4 e Muon ×1, **Joint ×4** con entrambi a ×4.
- Spiega cosa si impara dal confronto con Joint ×4. Era davanti ad AdamW ×4 nelle prime valutazioni, ma chiude a **2,994691**, ossia **0,005536 nat** sopra la configurazione scelta. A parità di picco AdamW, mantenere il picco originale di Muon ha dato la CE finale migliore.
- Accenna a **Muon ×4 da solo**. Ha chiuso a **3,019188** dopo interruzioni e ripetizioni di token. Il risultato è descrittivo, perché il totale delle esposizioni supera quello del controllo.

## 6. Le altre implementazioni in breve · 5:40–6:45

- Dai più spazio a **Full Multi-Head Attention**. Portando le teste key-value da 2 a 8, ottiene la CE più bassa tra le varianti esplorate, **2,984171**, con **il 6,04% di parametri in più**. La scelta di AdamW risponde alla domanda del progetto mantenendo fissa la capacità del modello.
- Cita **PLE pre-norm** e **PLE con scala ×8** come due piste esplorative. Entrambe migliorano di circa **0,010 nat** rispetto ai rispettivi controlli.
- Raggruppa in una frase **RoPE parziale, full softmax durante tutto il training, SwiGLU e cooldown con coseno o radice quadrata**. Nessuna di queste varianti ha superato la soglia di miglioramento rispetto al proprio controllo. La tabella a pagina 3 del report contiene i dettagli.

## 7. Benchmark, limiti e conclusione · 6:45–8:00

- Mostra il risultato complementare dei quattro benchmark zero-shot. La media **Avg4** passa dal **44,485%** del controllo al **44,043%** di AdamW ×4, un calo di **0,442 punti percentuali**. La CE e l’accuratezza sui benchmark misurano aspetti diversi della qualità.
- Circoscrivi l’evidenza. Il risultato proviene da **un solo seed** e da una validazione pubblica. L’audit ha rilevato sovrapposizioni esatte con il training che coprono il **3,43% dei target valutati**. [Audit del corpus](evidence/corpus/CORPUS_AUDIT.md)
- Chiudi tornando alla domanda iniziale. **A parità di token e parametri, quadruplicare il picco di AdamW ha ridotto la cross-entropy di 0,018984 nat nel confronto controllato.** È il risultato per cui avete scelto questa configurazione.
