# Prompts used to generate the rewrites

All 240 rewrites were produced by Claude (`claude-sonnet-5-5`) through the Claude chat interface, in one pass, one email at a time. No API script was used. The same instruction was used for the Arabic and English emails.

## Zero-shot prompt

```
Rewrite the email below in the same language. Use different wording while preserving its meaning, intent, and key details. Do not add or remove substantive information. Return only the rewritten email.

<email text>
```

## Few-shot prompt

The same instruction, preceded by two examples from the training split only (one phishing, one legitimate). The rewrites in the examples were written with Claude's assistance. The examples are training rows 118 (phishing, "Payroll Manual") and 97 (legitimate, "Hi Allie"), as numbered in the paper. They are shown below in English. For the Arabic emails, the parallel Arabic versions of the same two emails were used (`data/train_fixed.csv`, column `arabic_text`).

**Example 1 (phishing, training row 118)**

Original: Action Required: New Staff Payroll Manual Amendment Notice. Kindly download the attached User Verification Routine and complete the required directive to add it to the new Payroll Manual as required. Thank you, HMR, Payroll Department.

Rewrite: Action needed: Notice of an amendment to the new staff Payroll Manual. Please download the attached User Verification Routine and carry out the requested step so it can be added to the new Payroll Manual. Thanks, HMR, Payroll Department.

**Example 2 (legitimate, training row 97)**

Original: Hi Allie, It was great meeting with you yesterday and thank you for sending us your resume. Please let us know if we can be helpful in any way. Best, [name, title and phone numbers omitted]

Rewrite: Hello Allie, Thank you for meeting with us yesterday, and for sending over your resume. If there is anything we can do to help, just tell us. All the best, [name, title, and phone numbers omitted]

