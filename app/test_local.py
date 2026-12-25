from run import app


def test_local():
    client = app.test_client()
    assert client.get('/health').json['ready']
    assert client.get('/').status_code == 200
    assert client.post('/', data={'query': '  '}).status_code == 400
    assert client.get('/go?query=' + 'a'*1201).status_code == 400
    result = client.post('/', data={'query': 'We need water and food. <script>hi</script>'})
    assert b'Suggested topics' in result.data and b'<script>' not in result.data
    assert b'No topics matched' in client.post('/', data={'query':'zzzzqqqq'}).data
