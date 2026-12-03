# Red-team review of the finished report, slides and study kit (Nov 22, 2026)

Reviewer: a separate read-only agent (it did not write any of the material). Verdict of the first pass: **not approved**, one blocking finding. All findings were checked against the code and result files before acting; the table records what I did. A second read-only pass was run on the fixed material (see the end).

| # | Severity | Finding | Checked | Action |
|---|---|---|---|---|
| 1 | BLOCKING | The report and slides said guidance uses "with and without the text prompt", but the code uses a negative prompt as the second branch; the neutral control therefore differs in two ways | True (`prompts_chosen.json`, `sdedit()`) | Eq. 3 text, Section 5 control text, slides 6 and 12 and their notes, notebook notes and kit corrected; the control is described as not separating style words from the negative prompt; kit answer added (qa_prep 54) |
| 2 | IMPORTANT | "CLIP score ranks the other way" compared KID at strength 0.6 where content is not matched; at the matched strength 0.4 it is a near tie | True (`kid.json`) | Report, abstract, conclusion, slides 11 and 14, kit rewritten: KID mostly reflects the trade-off; no error bars |
| 3 | IMPORTANT | GAN S1 (0.381) is below real paintings (0.590); S1 is distance to the average Gram matrix | True | Sentence added to Section 5 and slide 9 notes; kit answer qa_prep 53 |
| 4 | IMPORTANT | Coherence missing from abstract and conclusion | True | Conclusion now gives a verdict per axis with the evidence level |
| 5 | IMPORTANT | H2 direction and the possible effect of the 256-512-256 resize and VAE | Plausible | Wording fixed and the confound stated as not isolated (no strength-0 H2 was run); kit answer qa_prep 55 |
| 6 | IMPORTANT | Study kit errors: Ukiyo-e 1,433 (should be 562), PSNR 21 dB (30.4), start timestep of strength 0.6 (581 is the 30th level), prompt rule, `report.pdf` name, seed-spread statement, H2 "bad" | All true | All corrected in cheatsheet, walkthrough, quiz, qa_prep; `report/report.pdf` now exists |
| 7 | IMPORTANT | Takeaways slide lacked learning, resources and AI use | True | Slide 15 has two columns (what I learned, how I worked) and the notes ask the student to cover learning and AI use; a disclosure sentence is in the report; qa_prep 60 |
| 9 | MINOR | "Every number is generated" is too strong | True | Abstract softened |
| 10 | MINOR | Guidance "slides along the same trade-off" | True | "roughly" |
| 11 | MINOR | Slide 9 said 0.958 only at 0.8; slide 12 notes on seed noise | True | Fixed (0.7 and 0.8; noise statement) |
| 12 | MINOR | Slide 6 ladder uses the long candidate prompt, not the frozen one | True | Caption and notes say so; figure not regenerated |
| 13 | MINOR | "Dips at 40k" is noise-level with one seed | True | "fluctuates" |
| 14 | MINOR | Missing QA_REPORT.md, MANIFEST.md, slide_numbers_check.txt | True at the time | Created in the packaging step |

Not changed on purpose: the 14-candidate scoring sentence in Section 1 (it documents the topic choice); slide 12 stays dense (it carries two required controls).

## Hard questions the reviewer would ask, and where the kit answers them
1. Why is the GAN's Gram distance lower than real paintings? qa_prep 53.
2. What is the unconditional branch, and does the neutral control isolate the prompt? qa_prep 54.
3. Is SDEdit's low H2 from upsampling and the VAE? qa_prep 55.
4. Is the equal-content win trivial at strength 0.4? qa_prep 46 and 56.
5. Why not say the CLIP score disagrees? qa_prep 57.
6. Walk through `ddim_step` for strength 0.7. qa_prep 58 and walkthrough C5.
7. Why `detach()` before the image pool and `.float()` losses? qa_prep 59, walkthrough B3 and B6.
8. Which parts did you design, which did AI write? qa_prep 60 (the student must answer in their own words).

## Second pass (read-only reviewer, after the fixes above)
Verdict: no remaining BLOCKING findings. It confirmed the report numbers, the KID claim at strength 0.4, the SDEdit H2 claim, the control numbers, the start timesteps, and that the slides carry no "empty text" claim. It found five IMPORTANT and several MINOR points, all valid, all fixed:

| Finding | Action |
|---|---|
| qa_prep 51 still said the KID "ranks them the other way" | rewritten (KID favours SDEdit only at strength 0.6; close at 0.4; not independent) |
| Abstract and conclusion said SDEdit "stylises more strongly" although my metrics favour the GAN at every strength | now "changes the photo much more ... to my eye looks more like the painter", with the GAN-ahead-at-every-strength statement |
| The metric-versus-eye mismatch was explained as "metrics compare at equal content only", which is wrong because S1 and S2 favour the GAN at every strength | explanation removed; the report, slide 11 and notes, qa_prep 51 and 56 now say the two disagree and give only the untested reasons (texture-statistic bias, probe near its ceiling) |
| "The GAN is more uniform across the image" | now "at equal content ... at the highest strength the two are tied" |
| Limitations said "the CLIP-based score disagrees" | now "KID is not an independent check" |
| H2 below photos named only SDEdit; GAN is also below | sentence rewritten, neutral round trip cited, "cannot explain the GAN's value" |
| H1 phrase "only as uniform as the photo" | "nearly as non-uniform" |
| Notebook note said Ukiyo-e 1,433 | patched to 562 train and 263 test (source and executed notebook) |
| Slide 14 block title and slide 15 wording | changed |
