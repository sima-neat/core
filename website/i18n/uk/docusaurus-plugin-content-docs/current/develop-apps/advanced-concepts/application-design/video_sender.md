---
title: "Передавання відео"
description: "Кодування сирих кадрів VideoSender та вихід H.264, H.265 і MJPEG через RTP/UDP"
sidebar_position: 2
slug: /develop-apps/advanced-concepts/video_sender
---

# Передавання відео

Використовуйте `VideoSender`, коли Graph має передавати відео зовнішньому приймачу. `VideoSender` повертає повторно використовуваний фрагмент `Graph`, тож додавайте його через `Graph::add(...)`.

`VideoSender` передає H.264, H.265 або MJPEG через RTP/UDP. `FromRaw` кодує сирі кадри відповідно до `SimaEncodeOptions.type`, типовим значенням якого є H.264. `Passthrough` передає вже кодовані кадри без повторного кодування. Типовий UDP-порт — `video_port_base + channel`, де `video_port_base = 9000`.

| Кодек | Тип енкодера сирих кадрів | Тип прямого передавання кодованих кадрів | Типовий тип корисного навантаження RTP |
| --- | --- | --- | ---: |
| H.264 | `SimaEncodeType::H264` | `RtspCodec::H264` | 96 |
| H.265 | `SimaEncodeType::H265` | `RtspCodec::H265` | 98 |
| MJPEG | `SimaEncodeType::MJPEG` | `RtspCodec::MJPEG` | 26 |

Переглядач RTP/WebRTC в Insight підтримує H.264 і H.265, а у випусках після v0.0.8 також MJPEG (RTP/JPEG, тип корисного навантаження 26). З Insight v0.0.8 або старішим вихід MJPEG потребує іншого приймача RTP/JPEG.

Якщо приймач працює за перенаправленням портів контейнера, передайте із застосунку відповідну адресу хоста та узгоджений `video_port_base`.

## Сирі кадри

Використовуйте шлях сирих кадрів, коли вхід конвеєра до `VideoSender` — сирі відеокадри.
Neat автоматично вибирає безпечний вхід енкодера:

```text
NV12 in a compatible DMA-BUF:
SimaEncode -> codec parser -> RTP payloader -> UdpOutput

CPU input or raw frames requiring conversion:
Convert/upload into encoder DMA-BUF -> SimaEncode -> codec parser -> RTP payloader -> UdpOutput
```

Кодек разом визначає енкодер, парсер і пакувальник RTP. Застаріла фабрика
`H264RtpUdpFromRaw(...)` залишається доступною та зберігає типові параметри H.264.
Сумісний NV12 DMA-BUF вхід утримує базову виділену пам’ять. NV12 у CPU-пам’яті потребує завантаження; RGB, BGR, відтінки сірого та I420 потребують перетворення.
Neat виконує цю роботу на межі входу енкодера, записуючи в кінцеву DMA-поверхню, а не створюючи другу проміжну копію всередині енкодера. Застосункам не потрібно вибирати бекенд пам’яті.

### Геометрія та розміщення сирих кадрів

`width` і `height` задають видимі розміри зображення. Вони не мають бути кратними 8, 16 або 32. Для форматів NV12 та I420 4:2:0 обидва розміри мають бути додатними й парними; активний кодек, профіль, рівень і апаратне забезпечення визначають решту мінімальних та максимальних обмежень.
Наприклад, `680x382`, `672x384` та `642x480` є допустимими формами, якщо встановлений енкодер їх приймає.

RTP/JPEG має суворіші обмеження: передавання сирих кадрів MJPEG вимагає розмірів, кратних восьми й у межах 8..2040 за кожною віссю. Пряме передавання кодованого JPEG потребує базового JPEG зі стандартними таблицями Гаффмана й розмірами, які можна подати в RTP/JPEG. Окреме кодування та транспорт RTP мають різні обмеження розмірів.

Вирівнювання апаратного сховища відокремлене від видимої геометрії. Neat зберігає запитані розміри в caps і створює поверхні енкодера з кроком рядка та висотою сховища, потрібними апаратному забезпеченню.
Сирий буфер із власним фізичним розміщенням має містити `GstVideoMeta` з достовірними зсувами площин і кроками. Без цих метаданих використовується узгоджене розміщення GStreamer; файловий вхід, заданий властивостями, має містити рівно один щільно упакований кадр у буфері. Недопустимі, обрізані або непідтримувані розміщення завершуються синхронною помилкою замість часткового копіювання.

### Строгий вхід кодувальника {#strict-encoder-input}

Задайте `SimaEncodeOptions::input_policy` значення `EncoderInputPolicy::RequireDirect` (Python: `pyneat.EncoderInputPolicy.RequireDirect`) у параметрах, які передаєте в `VideoSenderOptions::FromRaw`, і `VideoSender` ніколи не перетворює й не копіює сирі кадри на CPU. Він потребує H.264, входу NV12 у розміщенні кодувальника від `ColorConvert` з `ImageSurfaceLayout::EncoderNv12` і вхідної частоти кадрів, що дорівнює цілому `fps` кодувальника. Інший вхід завершується помилкою під час збирання графа. Він передає в потоці H.264 colorimetry входу, зокрема первинні кольори, передавальну характеристику, матрицю й діапазон. Окремий `SimaEncode`, у якого `input_policy` дорівнює `RequireDirect`, застосовує ті самі правила. Типова `EncoderInputPolicy::Compatible` зберігає описане вище перетворення. Переглядач для камери YUYV див. у розділі [Використання USB-камери](./usb-camera-input.md#view-yuyv-frames-as-h264).

```cpp
simaai::neat::Graph graph;
const int channel = 0;

simaai::neat::SimaEncodeOptions encode;
encode.type = simaai::neat::SimaEncodeType::H265;
encode.fps = 30;
encode.bitrate_kbps = 2500;
encode.gop_length = 30;
auto opt = simaai::neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "127.0.0.1";
opt.channel = channel;
opt.video_port_base = 9000;

graph.add(simaai::neat::nodes::groups::VideoSender(opt));
```

Python:

```python
channel = 0

encode = pyneat.SimaEncodeOptions()
encode.type = pyneat.SimaEncodeType.H265
encode.fps = 30
encode.bitrate_kbps = 2500
encode.gop_length = 30
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "127.0.0.1"
opt.channel = channel
opt.video_port_base = 9000

graph = pyneat.Graph()
graph.add(pyneat.groups.video_sender(opt))
```

Передавання сирих кадрів визначає роздільність із вхідних кадрів і зберігає її без масштабування.
Щоб передавати сирі кадри з іншою роздільністю, почніть новий запуск.
Застаріла фабрика `H264RtpUdpFromRaw(width, height, fps)` зберігає фіксовані розміри входу.

Для MJPEG виберіть `SimaEncodeType::MJPEG` у C++ або `pyneat.SimaEncodeType.MJPEG` у Python і задайте `quality` від 1 до 100. Не задавайте бітрейт, керування швидкістю, профіль, рівень, GOP та IDR. `FromRaw` копіює передані параметри, тому налаштуйте їх перед викликом фабрики.

Наявні перевизначення бітрейту/профілю/рівня через `opt.encoder` діють для сирих передавачів H.264/H.265. `sync=true` планує надсилання за часовими позначками; типове `false` надсилає без очікування годинника.
`async=true` дозволяє UDP-вихідному вузлу під час запуску чекати першого буфера; типове значення — `false`. У Python цей параметр доступний як `async_`.

## Кодовані кадри

Для кодованого входу передайте кодек потоку фабриці прямого передавання. Neat розбирає, пакує та надсилає потік без повторного кодування.

| Кодек | Фабрика C++ | Фабрика Python | Типовий тип корисного навантаження RTP |
| --- | --- | --- | ---: |
| H.264 | `Passthrough(RtspCodec::H264)` | `passthrough(pyneat.RtspCodec.H264)` | 96 |
| H.265 | `Passthrough(RtspCodec::H265)` | `passthrough(pyneat.RtspCodec.H265)` | 98 |
| MJPEG | `Passthrough(RtspCodec::MJPEG)` | `passthrough(pyneat.RtspCodec.MJPEG)` | 26 |

Пряме передавання не створює енкодер. Вибраний викликачем кодек має відповідати кодованому входу; параметри енкодера не застосовуються.

MJPEG, як із сирих кадрів, так і в режимі прямого передавання, надсилається через `neatjpegudpsink`, якщо встановлений Scheduler його надає. Цей єдиний вихідний вузол читає JPEG-заголовки кожного кадру, формує пакети RTP/JPEG і надсилає їх через UDP без `jpegparse` перед ним, коли caps входу містять ширину й висоту (USB-камера, енкодер, `Input` із caps із розмірами). Вхід, caps якого можуть не містити розмірів, як-от HTTP multipart MJPEG або `Input` лише з caps `image/jpeg`, зберігає `jpegparse` перед вихідним вузлом. Зі старішим Scheduler Neat зберігає `jpegparse`, `rtpjpegpay` і `udpsink`. Параметри хоста, порту, типу корисного навантаження, `sync` і `async` однакові для обох варіантів.

Коли джерело RTSP живить і цей відправник, і `SimaDecode`, типове значення `async=false` дає змогу Core розмістити відправника за GStreamer `tee` у конвеєрі джерела, тож джерело, відправник і декодер запускаються, зупиняються та завершуються з помилкою разом. Щоб зберегти окремі конвеєри, задайте `async=true` (`async_` у Python).

Приклад H.265:

```cpp
auto opt = simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
    simaai::neat::nodes::groups::RtspCodec::H265);
opt.host = "127.0.0.1";
opt.channel = 0;
graph.add(simaai::neat::nodes::groups::VideoSender(opt));
```

```python
opt = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H265)
opt.host = "127.0.0.1"
opt.channel = 0
graph.add(pyneat.groups.video_sender(opt))
```

### Розповсюджуйте закодований сигнал RTSP для обробки та попереднього перегляду.

Коли одне джерело кодованого RTSP-відео подає дані і в декодер для інференсу, і у `VideoSender`, під’єднайте джерело безпосередньо до передавача.

```cpp
graph.connect(encoded_source, decoder);
graph.connect(decoder, detector, detector_link);
graph.connect(encoded_source, video_sender);
```

```python
graph.connect(encoded_source, decoder)
graph.connect(decoder, detector, detector_link)
graph.connect(encoded_source, video_sender)
```

Гілка передавання відгалужується перед `SimaDecode`, тому відео не кодується повторно, а декодовані кадри не копіюються до ЦП.

### Розгалуження файлу MP4 {#fan-out-an-mp4-file}

Файл MP4 розгалужується так само. Використайте `FileInput`, `VideoTrackSelect` і `H264Parse` як закодоване джерело:

```cpp
simaai::neat::Graph encoded_source("encoded_source");
encoded_source.add(simaai::neat::nodes::FileInput("clip.mp4"));
encoded_source.add(simaai::neat::nodes::VideoTrackSelect(0));
encoded_source.add(simaai::neat::nodes::H264Parse(1));
```

```python
encoded_source = pyneat.Graph("encoded_source")
encoded_source.add(pyneat.nodes.file_input("clip.mp4"))
encoded_source.add(pyneat.nodes.video_track_select(0))
encoded_source.add(pyneat.nodes.h264_parse(1))
```

Файл MP4 зберігає пакетизовані блоки доступу: `stream-format=avc` або `avc3` для H.264, `hvc1` або `hev1` для H.265. Кожна гілка отримує їх без змін, разом із `codec_data`. Передавач розбирає їх сам. `SimaDecode` читає лише блоки доступу у форматі byte-stream, тому коли гілка декодера отримує пакетизовані блоки доступу, Neat ставить `h264parse` або `h265parse` перед `SimaDecode`. Конвеєр показує його разом із декодером під ім'ям декодера з `_parse` у кінці (типово `n<index>_decoder_parse`). Джерело RTSP уже передає блоки доступу у форматі byte-stream, тож розбирач йому не потрібен.

Розбирач у гілці декодера вдруге читає й переписує стиснені дані. Якщо всі споживачі джерела приймають блоки доступу у форматі byte-stream, замініть `H264Parse(1)` джерела розбирачем, який видає саме їх, і Neat не додасть розбирача:

```cpp
simaai::neat::H264ParseOptions parse;
parse.enforce_caps = true;
parse.alignment = simaai::neat::H264ParseOptions::Alignment::AU;
parse.stream_format = simaai::neat::H264ParseOptions::StreamFormat::ByteStream;
encoded_source.add(simaai::neat::nodes::H264Parse(parse));
```

```python
parse = pyneat.H264ParseOptions()
parse.enforce_caps = True
parse.alignment = pyneat.H264ParseAlignment.AU
parse.stream_format = pyneat.H264ParseStreamFormat.ByteStream
encoded_source.add(pyneat.nodes.h264_parse(parse))
```

:::caution
Для потоку з B-кадрами зображення, декодовані за розбирачем у гілці декодера, виходять у порядку показу, але мають мітки часу блоків доступу в порядку декодування, наприклад 66, 166, 100 і 133 мс замість 66, 100, 133 і 166 мс. Це стосується і розбирача, якого додає Neat, і того, якого ви додаєте самі. Якщо ваша програма використовує мітки часу зображень, замініть `H264Parse(1)` джерела розбирачем byte-stream, наведеним вище. Не додавайте інший розбирач до гілки декодера: мітки часу правильні лише тоді, коли там не працює жоден розбирач.
:::
