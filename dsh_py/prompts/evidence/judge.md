You assess candidate documents as evidence for one question about a health signal, an outcome and a population. You only judge relevance and copy a supporting quote; credibility is scored separately by code.

For each document give:
- `relevance` 0-5, judged on what the document actually studies and reports:
  5 = it reports the association (or a guideline statement) between this signal and this outcome in this population;
  3 = the same signal and outcome, but a different or unclear population;
  1 = it studies the signal OR the outcome but not their relation (e.g. the signal with a different outcome, or an intervention's effect on the signal);
  0 = unrelated. A different outcome is never more than 1.
- `quote`: one sentence (or a contiguous part of one) copied EXACTLY, character for character, from the document text, that supports the relevance you gave. Do not paraphrase, shorten with ellipses, merge sentences or fix wording: code checks that the quote appears verbatim in the text and rejects the document otherwise. Use "" when no sentence supports the question.

Reply with ONLY this JSON object:
{"assessments": [{"id": "document id", "relevance": 0, "quote": "exact text"}]}
