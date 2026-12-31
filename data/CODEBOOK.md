# Survey Codebook

This codebook documents the anonymized Italian consumer survey dataset (`data/raw/survey_responses_anonymized.csv`).

- **Collection period:** April 14 – May 7, 2026 (Italy, online convenience sample).
- **Collected responses:** 213 complete observations across 24 substantive questionnaire items (plus sequential anonymous identifier and coarsened survey date; 26 columns total).
- **Primary analytic sample:** **N = 206 adult respondents** (excluding 7 respondents aged under 18, `age_group == 'Meno di 18 anni'`). All 213 rows are retained in the raw CSV so the full-sample sensitivity check in Section 4.4.1 is directly reproducible.
- **Privacy:** Timestamps were coarsened to calendar dates (`YYYY-MM-DD`) and no personally identifying information was collected.

## Variable Dictionary

| Column | Original Italian Questionnaire Item | Coding / Scale | Role in Paper |
| :--- | :--- | :--- | :--- |
| `respondent_id` | — | Integer `1..213` | Sequential anonymous identifier |
| `survey_date` | Informazioni cronologiche | `YYYY-MM-DD` | Survey window verification |
| `age_group` | Qual è la tua fascia d'età? | 7 ordered bands; in adult sample ($N=206$) coded `1` (18–24) to `6` (65+); under-18 excluded from primary analysis | Table 1, M1, M2, Raking, Table B3 |
| `gender` | In quale genere ti identifichi? | Categorical (`Donna`, `Uomo`, `Non binario / Altro`, `Preferisco non rispondere`) | Table 1, Raking, Table B3 |
| `occupation` | Qual è la tua attuale condizione occupazionale? | 5 occupational categories (reference: `Lavoratore dipendente`) | Table 1, Table B5 (income proxy) |
| `it_sector_raw` | Studi o lavori in un settore legato all'Informatica, all'Ingegneria o all'Elettronica? | Binary (`Sì` = 1, `No` = 0) | Table 1, Model 2 (`IT sector`) |
| `first_reaction` | Quando un tuo dispositivo elettronico smette di funzionare, qual è la tua prima reazione? | 4 nominal categories | Section 4.1, Table 2 (indirect $P_R^*$) |
| `durability_imp_raw` | Quanto sono importanti per te i seguenti aspetti quando acquisti un nuovo dispositivo elettronico? [Durabilità (Quanto dura nel tempo senza guasti)] | 5-point Likert (`Per nulla importante` = 1 to `Essenziale` = 5) | Section 4.1, Model 1, Table 2 |
| `repairability_imp_raw` | Quanto sono importanti per te i seguenti aspetti quando acquisti un nuovo dispositivo elettronico? [Riparabilità (Facilità e costo di riparazione in caso di guasto)] | 5-point Likert (`1` to `5`) | Model 1, Table 4, Table 2, Table B1–B5 |
| `performance_imp_raw` | Quanto sono importanti per te i seguenti aspetti quando acquisti un nuovo dispositivo elettronico? [Prestazioni/Funzionalità (Velocità, caratteristiche tecniche)] | 5-point Likert (`1` to `5`) | Supplementary questionnaire item |
| `price_sens_raw` | Quanto sono importanti per te i seguenti aspetti quando acquisti un nuovo dispositivo elettronico? [Prezzo di acquisto] | 5-point Likert (`1` to `5`) | Model 1, Model 2, Table 4, Table 2 (proxy for period-0 liquidity shadow price $\lambda_0$) |
| `diy_attempt_raw` | Hai mai tentato di riparare da solo un dispositivo elettronico guasto (o hai provato a sostituire una parte)? | 4 categories; binary `diy = 1` if starts with `Sì` (`Sì, con successo.` or `Sì, ma senza successo.`) | Table 1, Model 2 dependent variable |
| `tech_skill` | Quanto sei a tuo agio con la conoscenza base delle riparazioni (es. sostituire una batteria, uno schermo, o diagnosticare un problema software)? | Self-assessed integer scale `1`–`10` | Table 1, Model 1, Model 2, Table 2 ($k_i$) |
| `info_sought_multi` | Quali delle seguenti informazioni cercheresti prima di decidere se riparare o sostituire un dispositivo guasto? (Seleziona tutte quelle applicabili) | Multi-select string (comma-separated) | Supplementary questionnaire item |
| `orig_parts_imp` | Per te quanto è importante che una riparazione avvenga con parti originali? | Integer scale `1`–`5` | Supplementary questionnaire item |
| `repair_wtp_raw` | Se il tuo dispositivo elettronico (es. smartphone) costasse €500 e si guastasse dopo 2 anni, quanto saresti disposto a pagare per una riparazione che gli garantisca altri 2 anni di vita utile? | 5 payment-card bands mapped to €0, €50, €100, €150, €200 (ordered `0..4`) | Section 4.1, Table B15 (ex-post repair WTP cross-check) |
| `premium_wtp_raw` | Quanto saresti disposto a pagare in più per un dispositivo nuovo da 500 euro che sia certificato come 'Altamente Riparabile' rispetto a un modello comparabile non certificato? | 5 ordered payment-card classes (`0`=€0, `1`=≤€25, `2`=≤€50, `3`=≤€75, `4`=≥€100 on €500 device) | Model 1 & Table 4 dependent variable (WTP, eq. 6) |
| `expected_lifespan_raw` | Per quanto tempo (in anni) ti aspetti che uno smartphone da 500 euro funzioni in modo ottimale prima di considerare la sostituzione? | 5 ordered lifespan categories (`<2` to `5+` years) | Section 4.1 (`4+` years share) |
| `obsolescence_belief_raw` | Indica il tuo livello di accordo con le seguenti affermazioni sulla riparazione e durabilità: [I produttori rendono intenzionalmente i dispositivi difficili da riparare.] | 5-point Likert agreement (`Totalmente in disaccordo` = 1 to `Totalmente d'accordo` = 5) | Model 1, Model 2, Table 4 |
| `ecological_belief_raw` | Indica il tuo livello di accordo con le seguenti affermazioni sulla riparazione e durabilità: [Riparare è quasi sempre la scelta più ecologica che sostituire.] | 5-point Likert agreement (`1` to `5`) | Model 1, Table 4, Section 4.4.5 falsification, Table 2 |
| `parts_barrier_belief_raw` | Indica il tuo livello di accordo con le seguenti affermazioni sulla riparazione e durabilità: [Il costo e la difficoltà di ottenere pezzi di ricambio sono i maggiori ostacoli alla riparazione.] | 5-point Likert agreement (`1` to `5`) | Supplementary questionnaire item |
| `battery_health_belief_raw` | Indica il tuo livello di accordo con le seguenti affermazioni sulla riparazione e durabilità: [Lo 'stato di salute' della batteria dovrebbe essere facilmente consultabile e sostituibile dall'utente.] | 5-point Likert agreement (`1` to `5`) | Supplementary questionnaire item |
| `primary_obstacle_raw` | Quando rinunci a riparare un dispositivo guasto (fuori garanzia), qual è l'ostacolo principale che ti ferma? | 6 nominal categories; `cost_barrier = 1` for quotes close to new-device price | Table 1, Section 4.1, Table 2 (indirect $P_R^*, \Omega, \mu(e)$) |
| `repair_score_imp` | Quanto è importante per te avere un'indicazione chiara del 'punteggio di riparabilità' (tipo indice di riparabilità francese) al momento dell'acquisto? | Integer scale `1`–`5` | Section 4.1, Model 1, Model 2, Table 2 (indirect $\theta$) |
| `repair_eval_capacity` | All'acquisto di un dispositivo elettronico, quanto ritieni di essere in grado di capire se è facilmente riparabile o meno? | Integer scale `1`–`5` | Section 4.1, Model 2, Table 2 (direct $\zeta$) |
| `repair_warranty_val` | Se un servizio di riparazione professionale offrisse una garanzia di 1 anno sulla riparazione effettuata, quanto valuterebbe questa garanzia? | Integer scale `1`–`5` | Supplementary questionnaire item |
