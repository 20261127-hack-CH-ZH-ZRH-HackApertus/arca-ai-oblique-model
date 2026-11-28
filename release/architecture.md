# Oblique classification path

```mermaid
flowchart LR
  train[Private training photos and provenance] --> split[Product-level split and exact-byte leakage checks]
  split --> fit[Training originals and eligible mirrored views]
  split --> held[Untouched validation photos]
  fit --> tune[Fit 41 Apertus output-token rows]
  tune --> verify[Compare with frozen checkpoint on six masked fields]
  held --> verify
  verify --> adapter[Select and record adapter]
  private[Private dev or final photo] --> encode[Official multimodal Apertus processor]
  adapter --> model[Native Apertus with fitted output rows]
  encode --> model
  model --> six[Choose one legal token per field]
  six --> submit[Validate all IDs, classes and official sample order]
```

The catalogue app sends visitor-owned review photos to the authenticated prediction service. A reviewer can inspect the six predictions and their trace, then submit a human decision checked against the stored revision. Competition batch inference only reads authorised files and writes a private prediction table.
