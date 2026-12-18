# Nigeria ICT and Economic Intelligence Platform (NIEIP)
3MTT | Data Science and Machine Learning

NIEIP is a research prototype developed through national/state analytics, native LGA analytics, integrated application development and later connectivity and evidence-governance enhancements. Historical regression experiments compare models against persistence. No model was promoted for operational forecasting.

## Run the demonstration
Open index.html in a browser. The standalone demonstration uses fictional districts and synthetic observations; it is not the original private backend or actual Nigerian measurements.

## Original research code
The research directory contains byte-preserved original state and LGA model evaluation scripts, not synthetic substitutes. They require separately authorized historical inputs. State evaluation uses a validated SQLite database; LGA evaluation expects the phase13 and phase14 candidate inputs at the relative paths specified in the script, plus output and evidence directories. Do not use arbitrary data to claim reproduction. Dependencies include numpy, pandas, scikit-learn, joblib and matplotlib. The state requirements file is preserved. No empirical inputs, fitted models or private application archives are included. The research scripts are not runnable end-to-end from this checkout alone.

## Data and limitations
See DATA_SOURCES.md. Provider references are not redistribution permission. Nighttime radiance is a proxy, not GDP; observations are not coverage estimates. The full private application is retained separately.

## Sharing status
Owner review candidate: confirm authority to share the selected source files before publishing. No open-source license or external clearance is asserted. Syntax and archive checks only; no new model execution or independent browser test. The participant previously reported successful synthetic demo checks. AI assistance was used in development and documentation.
