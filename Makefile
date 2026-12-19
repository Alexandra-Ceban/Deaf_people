check:
	./check_env.sh

install-mac:
	pip install -r requirements-mac.txt

app:
	python app.py

demo:
	./demo.sh