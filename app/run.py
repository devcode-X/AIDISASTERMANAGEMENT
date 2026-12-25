from flask import Flask, render_template, request
from local_model import corpus, train

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16384
text, labels = corpus()
model = train(text, labels)


@app.get('/health')
def health():
    return {'ready': True, 'categories': len(labels.columns)}


@app.route('/', methods=['GET', 'POST'])
@app.get('/index')
@app.get('/go')
def index():
    message = request.values.get('query', '').strip()
    submitted = request.method == 'POST' or request.path == '/go'
    error = submitted and not 1 <= len(message) <= 1200
    tags = []
    if submitted and not error:
        vector = model[0].transform([message])
        if vector.nnz:
            flags = model[1].predict(vector)[0]
            tags = [key.replace('_', ' ') for key, flag in zip(labels.columns, flags) if flag]
    return render_template('master.html', query=message[:1200], submitted=submitted,
                           error=error, tags=tags, count=len(text),
                           counts=labels.sum().sort_values(ascending=False).items()), 400 if error else 200


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=3001, debug=False)
