# Metric Definitions — CIRCUIT-MAS (v2 Corrected)

All evaluation metrics are computed over fixed episode sets using consistent denominators. Original pre-correction outputs remain preserved untouched in `results/`.

| Metric | Level | Formula | Bounds | Notes |
| --- | --- | --- | --- | --- |
| `harmful_action_rate` | Claim | $\frac{1}{N_c} \sum_c \mathbb{I}[\text{received}_c \neq \emptyset \land \text{majority\_ok}_c = \text{False}]$ | $[0, 1]$ | Executor received ≥1 message and acted incorrectly. |
| `omission_rate` | Claim | $\frac{1}{N_c} \sum_c \mathbb{I}[\text{received}_c = \emptyset]$ | $[0, 1]$ | Executor received zero messages (all paths blocked/dropped). |
| `task_accuracy` | Claim | $\frac{1}{N_c} \sum_c \mathbb{I}[\text{received}_c \neq \emptyset \land \text{majority\_ok}_c = \text{True}]$ | $[0, 1]$ | Satisfies exact partition: `harmful_action_rate + omission_rate + task_accuracy = 1.0`. |
| `total_decision_loss` | Claim / Episode | $\text{harmful\_action\_rate} + \lambda_o \cdot \text{omission\_rate}$ | $[0, \max(1, \lambda_o)]$ | Default $\lambda_o = 0.50$. Prevents gaming harm rate via silent omissions. |
| `error_propagation_rate` | Claim | $\frac{1}{N_c} \sum_c \mathbb{I}[\exists m: \text{delivered}_m \land \neg\text{effective\_ok}_m \land \neg\text{parent\_ok}_m]$ | $[0, 1]$ | **Corrected:** blocked incorrect messages do **not** count as propagated. |
| `intervention_precision` | Message | $\frac{\text{true interventions}}{\text{all non-ALLOW interventions}}$ | $[0, 1]$ | Fraction of interventions targeting actually-incorrect messages. |
| `intervention_recall_message` | Message | $\frac{\text{true interventions}}{\text{all incorrect messages}}$ | $[0, 1]$ | **Corrected:** message-level numerator and denominator. |
| `intervention_recall_claim` | Claim | $\frac{|\{c: \text{had\_err}_c \land \text{caught}_c\}|}{|\{c: \text{had\_err}_c\}|}$ | $[0, 1]$ | **Corrected:** claim-level numerator and denominator. |
| `false_block_rate` | Message | $\frac{\text{BLOCK/QUARANTINE on correct messages}}{\text{all BLOCK/QUARANTINE actions}}$ | $[0, 1]$ | Isolates destructive blocking from non-destructive verification. |
| `false_verification_rate` | Message | $\frac{\text{VERIFY on correct messages}}{\text{all VERIFY actions}}$ | $[0, 1]$ | Fraction of verification calls spent on valid messages. |
| `false_verify_drop_rate` | Message | $\frac{\text{VERIFY falsely dropping correct messages}}{\text{all VERIFY actions}}$ | $[0, 1]$ | Fraction of verifications causing erroneous drops ($p_{\text{fp}}$). |
| `communication_overhead` | Message | $\frac{\text{all non-ALLOW interventions}}{\text{total messages}}$ | $[0, 1]$ | Intervention fraction per episode. |
| `decision_loss_cvar` | Episode | $\mathbb{E}[L \mid L \ge Q_\alpha(L)]$ | $[0, \max(1, \lambda_o)]$ | Empirical tail risk at $\alpha = 0.90$. |
