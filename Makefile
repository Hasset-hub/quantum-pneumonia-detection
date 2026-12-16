.PHONY: install data train eval finetune embed embed-imagenet baseline1 heads sweep-data sweep-data-imagenet sweep-circuit test serve

install:
	pip install -r requirements.txt

data:
	python -m qpd.data

# Full main pipeline, in order. NOTE: `finetune` needs the GPU.
train: finetune embed embed-imagenet heads baseline1

# Test-set evaluation (task N3).
eval:
	@test -f src/qpd/evaluate.py || { echo "src/qpd/evaluate.py not written yet (task N3)" >&2; exit 1; }
	python -m qpd.evaluate

finetune:
	python -m qpd.train stage=finetune

embed:
	python -m qpd.train stage=embed

embed-imagenet:
	python -m qpd.train stage=embed backbone=imagenet

baseline1:
	python -m qpd.train --multirun stage=head head=logreg backbone=imagenet seed=0,1,2

heads:
	python -m qpd.train --multirun stage=head head=logreg,mlp,quantum seed=0,1,2

sweep-data:
	python -m qpd.train --multirun stage=head head=mlp,quantum data_frac=0.01,0.05,0.25,1.0 seed=0,1,2

# Experiment 1 without leakage from the full training set: the frozen ImageNet backbone has never seen an X-ray.
sweep-data-imagenet:
	python -m qpd.train --multirun stage=head backbone=imagenet head=logreg,mlp,quantum data_frac=0.01,0.05,0.25,1.0 seed=0,1,2

sweep-circuit:
	python -m qpd.train --multirun stage=head head=mlp,quantum quantum.n_qubits=4,6,8 quantum.n_layers=1,2,4 seed=0,1,2

test:
	pytest -q

serve:
	uvicorn app.main:app --reload
