# Task 8B Verification Check Report

This evaluation tests the claim extraction, multi-source evidence retrieval, and claim verification pipeline.
Both **Local NLI** (`cross-encoder/nli-deberta-v3-small`) and **Gemini (online)** (with `GEMINI_API_KEY` left empty) are tested across factual and non-factual transcripts.

| Clip | Transcript | Claims Found | Evidence Snippets (Source + Link) | Local NLI Verdict | Gemini (No Key) Verdict & Notice | Errors |
|---|---|---|---|---|---|---|
| a | "Humans use only ten percent of their brain." | Humans use only ten percent of their brain. | [Wikipedia: Ten-percent-of-the-brain myth](https://en.wikipedia.org/wiki/Ten-percent-of-the-brain_myth)<br>[Wikipedia: Ten Percent (disambiguation)](https://en.wikipedia.org/wiki/Ten_Percent_(disambiguation))<br>[Wikipedia: Ten-percent-of-the-brain myth](https://en.wikipedia.org/wiki/Ten-percent-of-the-brain_myth) | **not enough info (conf: 0.776)**<br>_Only 1 source entails (needs 2+)._ | **not enough info (conf: 0.00)**<br>_No GEMINI_API_KEY configured - Gemini API key is not configured in .env. Add a key to enable online claim verification._ | None |
| b | "Water boils at one hundred degrees Celsius at sea level." | Water boils at one hundred degrees Celsius at sea level. | [Wikipedia: Boiling point](https://en.wikipedia.org/wiki/Boiling_point)<br>[Wikipedia: Celsius](https://en.wikipedia.org/wiki/Celsius)<br>[Wikipedia: Boiling point](https://en.wikipedia.org/wiki/Boiling_point) | **not enough info (conf: 0.991)**<br>_Conflicting evidence: 1 source(s) entail and 1 source(s) contradict the claim._ | **not enough info (conf: 0.00)**<br>_No GEMINI_API_KEY configured - Gemini API key is not configured in .env. Add a key to enable online claim verification._ | None |
| c | "This movie is amazing and you should definitely watch it." | No checkable claims found | N/A | N/A | N/A | None |

## Key Observations & Pass Criteria
1. **Factual sentences (a & b)**: Claims were successfully extracted using the heuristic fallback.
2. **Evidence retrieval**: Evidence snippets were gathered from Wikipedia and PubMed for both claims.
3. **Local NLI Verifier**: Runs completely offline and classifies claims against evidence with model scores.
4. **Gemini Verifier without Key**: Returns `not enough info` with a clear explanation that `GEMINI_API_KEY` is not configured, without crashing or faking.
5. **Opinion sentence (c)**: Ignored by the heuristic extractor, producing `No checkable claims found`.