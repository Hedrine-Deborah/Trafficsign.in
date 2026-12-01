# Traffic Sign Detection for Smart Transportation

A web app that detects traffic signs in a road image and warns the driver with a **text alert** and a **voice alert**.

Upload a road image, set a confidence threshold, and the app draws a box around each sign it finds, shows a message such as "No waiting zone ahead", and speaks the message aloud so the driver does not need to read the screen.

> **Note:** the detection model is **pretrained** by another developer (see Credits). It was not trained by me. My work is the web interface, the alert logic, the voice output and the testing.

## Live Demo

Try the app here: **[Open Traffic Sign Detection App](https://trafficsignin-r2cq934bq3rxk4b9fwetyq.streamlit.app/)**

> The app may take a few seconds to wake up if it has been idle.

## Features

- Image upload with a confidence slider (0.1 to 0.9)
- Detection of 21 traffic sign classes with boxes and confidence scores
- A driver alert message for every sign class
- Spoken alert using text-to-speech

## Tech stack

| Tool | Use |
| --- | --- |
| Python | All the code |
| [Ultralytics YOLOv8](https://docs.ultralytics.com) | Loads the model and runs detection |
| [Nughm3/yolov8-traffic-signs](https://huggingface.co/Nughm3/yolov8-traffic-signs) | Pretrained model, 21 sign classes |
| [Streamlit](https://streamlit.io) | Web interface and hosting (Streamlit Community Cloud) |
| [gTTS](https://gtts.readthedocs.io) | Text-to-speech |
| Google Colab | Where I developed and tested the project |

## How it works

1. The user uploads a road image.
2. The pretrained YOLOv8 model detects the signs (detections below the confidence threshold are dropped).
3. `make_alert` turns each sign name into a driver message using a dictionary.
4. The app shows the annotated image and the text alert, and gTTS speaks the alert.

## Run it

**Online:** use the [Live Demo](https://trafficsignin-r2cq934bq3rxk4b9fwetyq.streamlit.app/) above. No installation needed.

**Locally**

```bash
git clone https://github.com/Hedrine-Deborah/Trafficsign.in.git
cd Trafficsign.in
pip install -r requirements.txt
streamlit run app.py
```

Open the local link that Streamlit prints. The model downloads automatically on the first run.

## Results

Tested on 11 images, each showing one clear sign: **9 correct (about 82%)**.

| No. | Real sign | Model output | Correct |
| --- | --- | --- | --- |
| 1 | No waiting | No waiting zone ahead | Yes |
| 2 | Speed limit 30 | Speed limit 30 | Yes |
| 3 | Speed limit 60 | Speed limit 60 | Yes |
| 4 | Speed limit 50 | Speed limit 50 | Yes |
| 5 | Pedestrian crossing | Pedestrian crossing ahead | Yes |
| 6 | Bump | No signs detected | **No** |
| 7 | Crossroads | Parking area | **No** |
| 8 | Stop | Stop sign ahead, stop the vehicle | Yes |
| 9 | Round-about | Roundabout ahead | Yes |
| 10 | Bump | Speed bump ahead, slow down | Yes |
| 11 | Speed limit 40 | Speed limit 40 | Yes |

The two failures: a speed bump was missed, and a crossroads sign (not one of the 21 classes) was guessed as parking.

## Limitations

- Only 21 sign classes, so unknown signs can get a wrong label.
- The model always picks the closest class, so a low confidence threshold lets wrong guesses through.
- Pretrained on other data, so it can confuse some Indian road signs (for example, overhead 80 and 100 speed signs).
- Small test set (11 images). Images only, no video yet.

## Future work

- Test on more and busier road images
- Show "sign not recognised" for low-confidence detections
- Add video and live camera input
- Longer term: train or fine-tune a model on Indian traffic signs

## Credits

- Pretrained model: [Nughm3/yolov8-traffic-signs](https://huggingface.co/Nughm3/yolov8-traffic-signs) on Hugging Face
- [Ultralytics YOLOv8](https://docs.ultralytics.com), [Streamlit](https://streamlit.io), [gTTS](https://gtts.readthedocs.io)
