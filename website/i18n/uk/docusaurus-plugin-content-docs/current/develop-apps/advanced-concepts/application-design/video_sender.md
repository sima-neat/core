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

## Передавання відео на бекенді Dataflow {#dataflow-backend}

Програма працює на бекенді Dataflow, якщо вона не [вибирає бекенд GStreamer](/develop-apps/contribute/architecture#pushpull-runtime-model). На бекенді Dataflow `VideoSender` передає як H.264 декодовані кадри камери або кадри, які ваша програма надсилає через push. Він також передає власний потік H.264 або H.265 камери без змін. Розділи після цього описують бекенд GStreamer.

### Передавання відео з камери {#dataflow-camera}

Створіть передавач за допомогою `VideoSenderOptions::FromRaw` і під’єднайте до нього камеру. Камера може одночасно живити `Output`, моделі та інші передавачі або лише цей передавач:

```cpp
namespace neat = simaai::neat;

neat::nodes::groups::RtspDecodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

neat::SimaEncodeOptions encode;
encode.fps = 30;
encode.bitrate_kbps = 4000;
auto opt = neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "192.168.1.10";

const neat::Graph source = neat::nodes::groups::RtspDecodedInput(camera);
neat::Graph graph;
graph.connect(source, neat::nodes::Output("frames"));
graph.connect(source, neat::nodes::groups::VideoSender(opt));
```

```python
camera = pyneat.RtspDecodedInputOptions()
camera.url = "rtsp://192.168.1.20/stream"

encode = pyneat.SimaEncodeOptions()
encode.fps = 30
encode.bitrate_kbps = 4000
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "192.168.1.10"

source = pyneat.groups.rtsp_decoded_input(camera)
graph = pyneat.Graph()
graph.connect(source, pyneat.nodes.output("frames"))
graph.connect(source, pyneat.groups.video_sender(opt))
```

- Камера — це `RtspDecodedInput` або `CameraInput` (MIPI чи USB), що видає кадри `NV12`. Апаратний енкодер читає їх на місці, без копіювання, і кожне зображення передається одразу після кодування.
- Відео має розмір кадрів камери. `H264RtpUdpFromRaw(width, height, fps)` має вказувати саме цей розмір.
- Для 1280x720 і 1920x1080 рівень, занизький для частоти кадрів, підвищується. Для іншого розміру задайте відповідний `level`, наприклад `5.1` для 3840x2160 за 30 кадрів на секунду.
- `async` не має ефекту.
- У графі, що містить лише передавачі, немає чого отримувати через pull. Якщо енкодер зазнає збою, `Run::last_error()` повідомляє про це з кодом `codec.encode_failed`.

### Передавання потоку камери без змін {#dataflow-camera-stream}

IP-камера вже видає H.264 або H.265. Щоб показати його в програмі перегляду, передавайте цей потік без декодування й повторного кодування: створіть передавач за допомогою `VideoSenderOptions::Passthrough` і під’єднайте до нього `RtspEncodedInput` камери. Поруч із передавачем можуть бути декодер, модель за ним і `Output`:

```cpp
namespace neat = simaai::neat;

neat::nodes::groups::RtspEncodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

auto opt = neat::nodes::groups::VideoSenderOptions::Passthrough(
    neat::nodes::groups::RtspCodec::H264);
opt.host = "192.168.1.10";

const neat::Graph source = neat::nodes::groups::RtspEncodedInput(camera);
neat::Graph decoder;
decoder.add(neat::nodes::SimaDecode());

neat::Graph graph;
graph.connect(source, neat::nodes::groups::VideoSender(opt));
graph.connect(source, decoder);
graph.connect(decoder, neat::nodes::Output("frames")); // or your model
```

```python
camera = pyneat.RtspEncodedInputOptions()
camera.url = "rtsp://192.168.1.20/stream"

opt = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H264)
opt.host = "192.168.1.10"

source = pyneat.groups.rtsp_encoded_input(camera)
decoder = pyneat.Graph()
decoder.add(pyneat.nodes.sima_decode())

graph = pyneat.Graph()
graph.connect(source, pyneat.groups.video_sender(opt))
graph.connect(source, decoder)
graph.connect(decoder, pyneat.nodes.output("frames"))  # or your model
```

- **Кодек.** Камера видає H.264 або H.265, і `Passthrough` називає той самий кодек. Для камери H.265 також установіть H.265 у `RtspEncodedInputOptions::codec` і в `SimaDecodeOptions::type` декодера; `Output` її блоків доступу не може бути поруч із декодером. Для передавання MJPEG без змін потрібен бекенд GStreamer.
- **Що отримує програма перегляду.** Кожен блок доступу таким, яким його створила камера, одразу після надходження, з власним часом камери як часом RTP. Перед кожним ключовим кадром є SPS і PPS (для H.265 також VPS), тому програма перегляду, що під’єдналася пізніше, бачить зображення з наступного ключового кадру. `Output` тих самих блоків доступу теж отримує їх там, незалежно від `h264_parse_config_interval`.
- **Мережа, повільніша за камеру.** Передавач ніколи не сповільнює камеру чи декодер. Чекати можуть до 16 блоків доступу або стільки, скільки вміщує `Queue` перед передавачем (щонайбільше 256). Понад це передавач пропускає найновіший блок, доки не з’явиться місце, а новий ключовий кадр замінює всі, що чекають. Тоді програма перегляду показує помилки до наступного ключового кадру. `MeasureReport::counters.outputs_dropped` рахує блоки доступу, які не було передано повністю.
- `async` не має ефекту. З’єднання з `GraphLinkPolicy::RealtimeLatestByStream` перед передавачем приймається й нічого не відкидає.

### Передавання кадрів, які ваша програма надсилає через push {#dataflow-pushed-frames}

Під’єднайте `Input` до передавача й надсилайте кожне зображення через push:

```cpp
namespace neat = simaai::neat;

neat::InputOptions frames;
frames.payload_type = neat::PayloadType::Image;
frames.format = neat::FormatTag::RGB;
frames.width = 1280;
frames.height = 720;
frames.fps_n = 30; // only the GStreamer backend needs it

neat::SimaEncodeOptions encode;
encode.fps = 30;
encode.bitrate_kbps = 4000;
auto opt = neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "192.168.1.10";

neat::Graph graph;
graph.connect(neat::nodes::Input("video", frames), neat::nodes::groups::VideoSender(opt));
neat::Run run = graph.build();

cv::Mat picture(720, 1280, CV_8UC3);
while (draw_next(picture)) { // your function: fills the RGB picture, false at the end
  const auto frame = neat::Tensor::from_cv_mat(picture, neat::ImageSpec::PixelFormat::RGB);
  if (!run.push("video", neat::TensorList{frame})) {
    break;
  }
}
run.close_input();
run.stop();
```

```python
frames = pyneat.InputOptions()
frames.payload_type = pyneat.PayloadType.Image
frames.format = pyneat.Format.RGB
frames.width = 1280
frames.height = 720
frames.fps_n = 30  # only the GStreamer backend needs it

encode = pyneat.SimaEncodeOptions()
encode.fps = 30
encode.bitrate_kbps = 4000
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "192.168.1.10"

graph = pyneat.Graph()
graph.connect(pyneat.nodes.input("video", frames), pyneat.groups.video_sender(opt))
run = graph.build()

for picture in pictures():  # your generator: RGB arrays of shape (720, 1280, 3), uint8
    if not run.push("video", [picture], copy=True, image_format=pyneat.PixelFormat.RGB):
        break
run.close_input()
run.stop()
```

- **Формати.** Надсилайте кадри `NV12`, `RGB` або `BGR`. `NV12` один раз копіюється в компонування енкодера. `RGB` і `BGR` перетворюються на `NV12` на EV74. Для іншого формату, наприклад `GRAY8`, поставте перед передавачем `ColorConvert`.
- **Розмір.** Ширина й висота відео мають бути парними. Розмір незмінний протягом `Run`: це розмір, указаний в `Input`, а якщо його не вказано — розмір першого кадру. Кадр іншого розміру відхиляється під час push з кодом `misconfig.input_shape`, і `Run` працює далі. Щоб передавати інший розмір, створіть інший `Run`.
- **Власні вузли зображень.** Між `Input` і передавачем можна поставити `Resize` і `ColorConvert`. Останнім має бути `ColorConvert` до `ImageFormat::NV12` з `ImageSurfaceLayout::EncoderNv12`.
- **Кілька передавачів.** Один `Input` може живити кілька передавачів, але більше нічого. Щоб передати кадри також моделі чи `Output`, надсилайте їх у другий `Input`.
- **Час.** Час RTP кадру — це його `Sample::pts_ns`. Якщо його не вказано, `Run` надає кадру час виклику push. Указуйте час для всіх кадрів або для жодного, бо ці два годинники мають різні точки відліку. `encode.fps` не задає темп передавання кадрів. Енкодер розподіляє бітрейт відповідно до цього значення, тому задайте частоту, з якою ви надсилаєте кадри.
- **Програма, швидша за енкодер.** `push` чекає на вільне місце, тому жоден кадр не відкидається. Він повертає `false`, якщо `Run` зупинено або місце не звільнилося вчасно. `try_push` не чекає: [`RunOptions::overflow_policy`](/develop-apps/advanced-concepts/timing_model) визначає, чи він відхиляє новий кадр, чи відкидає найстаріший. З одним передавачем `MeasureReport::counters.inputs_dropped` рахує відкинуті кадри. З кількома передавачами й політикою, що відкидає кадри, один передавач може пропустити кадр, який передає інший.
- **Завершення.** Викличте `close_input()`, а потім `stop()`. `stop()` спершу передає кадри, що ще чекають, протягом щонайбільше двох секунд. Без `close_input()` він їх відкидає.
- **Колір.** `RGB` і `BGR` стають `NV12` повного діапазону з матрицею BT.601 до 576 рядків і BT.709 понад це. Потік H.264 указує матрицю й діапазон, тому програма перегляду може показати правильні кольори. Щоб вибрати матрицю, використайте власний `ColorConvert` і задайте `color.matrix`. Тоді потік указує її, але не вказує кольору, якщо ви задали `input_colorimetry`. Для `NV12`, який ви надсилаєте, потік нічого не вказує, бо колір знає лише ваша програма. Тоді програми перегляду зазвичай припускають обмежений діапазон.
- **Бекенд GStreamer.** Та сама програма працює там, якщо `Input` указує частоту кадрів через `InputOptions::fps_n`. Без неї не передається жодне зображення. Бекенд Dataflow її не потребує.

`level`, `async` і `Run::last_error()` працюють так само, як для відео з камери.

### Відкинуті кадри, пам’ять і швидкість {#dataflow-sender-limits}

Передавач кадрів камери ніколи не сповільнює камеру, моделі чи `Output`. Коли він відстає, він відкидає власний найстаріший кадр і передає найновіший. Щоб більше кадрів могли чекати, поставте перед ним `Queue`. Ця `Queue` також відкидає кадри незалежно від своєї політики: найстаріший кадр або, з `OverflowPolicy::DropIncoming`, новий. Передавач кадрів, надісланих через push, натомість дотримується `RunOptions::overflow_policy`.

`MeasureReport::counters.outputs_dropped` охоплює кадри, які передавачі відкинули або не змогли передати повністю. З `SIMA_GRAPH_DEBUG=1` метод `Run::stop()` також виводить рядок для кожного передавача.

Кожен передавач утримує в енкодері до `num_buffers` кадрів (2, якщо значення не задано, щонайбільше 16). Із кадрів камери чекає ще один або стільки, скільки вміщує його `Queue`. Для кадрів, надісланих через push, `RunOptions::queue_depth` визначає, скільки їх може чекати, а `Queue` додає свої місця. Кадр займає приблизно 1.5 MB за розміру 1280x720 і 12.5 MB за 3840x2160.

Усі передавачі спільно використовують один апаратний енкодер. За порядком величини він кодує загалом близько 340 зображень на секунду за розміру 1280x720, тобто десять камер по 30 кадрів на секунду. Це виміряне значення, а не гарантія. Понад нього кожен передавач кадрів камери відкидає кадри.

Кадри, надіслані через push, спершу копіюються або перетворюються. Одна плата Modalix передавала такі потоки по 30 кадрів на секунду кожен. Це також порядок величини, а не гарантія:

| Надіслані кадри | 1920x1080 | 1280x720 |
| --- | --- | --- |
| `NV12` | Потоків: 4 | Потоків: 8 |
| `RGB` | Потоків: 2 | Потоків: 4 |

Коли приймач працював на тій самій платі, жоден пакет не було втрачено, а 300 кадрів розміру 1280x720, надісланих без пауз, надійшли всі.

### Що відхиляє бекенд Dataflow {#dataflow-sender-refusals}

`Graph::build` відхиляє наведене нижче з помилкою, що називає передавач або вузол. Помилка також пояснює, як вибрати бекенд GStreamer, який підтримує інші кодеки та `sync`.

| Відхиляється | Що використати на бекенді Dataflow |
| --- | --- |
| Кодування H.265 або MJPEG | `SimaEncodeType::H264` |
| `Passthrough` для MJPEG | Камера, налаштована на H.264 або H.265, або `FromRaw` після декодованої камери, що кодує кадри знову |
| `Passthrough` для блоків доступу, які ваша програма надсилає через push | Надсилайте через push декодовані кадри й передавайте їх за допомогою `FromRaw` |
| Результати моделі та кадри камери за вузлами зображень, як-от `Resize` | Отримайте їх через pull і надсилайте зображення для передавання в `Input`, що живить передавач |
| `Input`, що живить передавач, а також модель або `Output` | Окремий `Input` лише для передавачів: надсилайте кожен кадр в обидва |
| `Queue`, що відкидає кадри, між `Input` і передавачем | `Queue`, що блокує, і `RunOptions::overflow_policy`, щоб відкидати під час push |
| Кадри `NV16` або `YUYV` | Камера або формат камери, що видає `NV12` |
| Кілька камер або `Input` в один передавач | Окремий `VideoSender` для кожного джерела, кожен зі своїм `channel` |
| `sync = true` | `sync = false`: кожне зображення передається одразу після кодування |
| `EncoderInputPolicy::RequireDirect` для кадрів, надісланих через push | `EncoderInputPolicy::Compatible` або власний `ColorConvert` з `ImageSurfaceLayout::EncoderNv12` перед передавачем |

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
