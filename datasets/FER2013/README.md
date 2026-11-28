# FER2013 dataset

The images are not committed. Create them with

    .venv/bin/python -m ml.prepare_fer2013

which downloads the three Parquet files of the Hugging Face mirror
`Aaryan333/fer2013_train_publicTest_privateTest`, checks each file's SHA-256,
and writes re-encoded 48x48 PNGs to `train/` (Training), `val/` (PublicTest)
and `test/` (PrivateTest), one folder per class.
