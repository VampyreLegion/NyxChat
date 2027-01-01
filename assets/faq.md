1.  pytorch3d fails to install\
    build from source

```bash
git clone https://github.com/facebookresearch/pytorch3d.git
python setup.py install
```

2.  websocketWebSocket errors\
    edit python/site-packages/flask\_sockets.py

```python
change self.url_map.add(Rule(rule, endpoint=f)) to
self.url_map.add(Rule(rule, endpoint=f, websocket=True))
```

3. protobufversion too high

```bash
pip uninstall protobuf
pip install protobuf==3.20.1
```

4. The avatar does not blink\
add the following steps when training the model

> Obtain AU45 for eyes blinking.\
> Run FeatureExtraction in OpenFace, rename and move the output CSV file to data/\<ID>/au.csv.

Copy au.csv into this project's data directory

5. Add a background image to the avatar

```bash
python app.py --bg_img bc.jpg
```

6. A self-trained model fails with a dimension mismatch\
use wav2vec to extract audio features during training

```bash
python main.py data/ --workspace workspace/ -O --iters 100000 --asr_model cpierse/wav2vec2-large-xlsr-53-esperanto
```

7. RTMP push fails — wrong ffmpeg version
Forum users report ffmpeg 4.2.2 works; exactly which versions fail is unclear. Rule of thumb: run ffmpeg and check its banner for libx264 — without it, it will not work
```
--enable-libx264
```
8. Swap in a self-trained model
```python
.
├-- data
│   ├-- data_kf.json  (matches transforms_train.json from the training data)
│   ├-- au.csv
│   ├-- pretrained
│   └-- └-- ngp_kf.pth  (the trained model, e.g. ngp_ep00xx.pth)

```


Other references
https://github.com/lipku/metahuman-stream/issues/43#issuecomment-2008930101


