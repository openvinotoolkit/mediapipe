// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Compares two ways of feeding video into the same OpenVINO detection model
// (YOLOX: outputs "boxes" [1,N,5] and "labels" [1,N]) through MediaPipe
// graphs, one graph per stream, all sharing one session:
//   ocv  OpenCV CPU decode and resize in the caller, BGR host tensor into
//        OpenVINOInferenceCalculator TENSORS. This is what an OVMS client
//        does today, without the gRPC hop.
//   mpi  GstVideoSourceCalculator GPU decode and scale, VA surface into
//        OpenVINOInferenceCalculator VIDEO_FRAME (zero-copy).
// Latency is measured from "decoded and scaled frame available" to
// "detections available" (score filter and NMS included).

#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "opencv2/imgproc.hpp"
#include "opencv2/videoio.hpp"
#include "openvino/openvino.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Config {
  std::string pipeline = "mpi";
  std::string model;
  std::string video;
  std::string device = "GPU";
  std::string render_node = "/dev/dri/renderD128";
  std::string hint = "THROUGHPUT";
  // GPU+THROUGHPUT enables auto-batching by default: 1 s batch timeout per
  // request when a batch never fills, and it rejects VA surface inputs.
  std::string auto_batch = "NO";
  int width = 640;
  int height = 640;
  int warmup = 100;
  int frames = 1000;
  int streams = 1;
  int nireq = 0;  // 0: one request per stream
  int auto_batch_timeout = 0;  // ms, 0: OpenVINO default (1000)
  int queue = 2;  // MediaPipe max_queue_size: frames waiting per stream
  int decode_queue = 0;  // mpi: QUEUE_DEPTH of the source, 0 = default
  double score_threshold = 0.3;
  double iou_threshold = 0.5;

  bool Mpi() const { return pipeline == "mpi"; }
  int64_t Total() const { return static_cast<int64_t>(warmup) + frames; }
  int Nireq() const { return nireq > 0 ? nireq : streams; }
};

Config ParseArgs(int argc, char** argv) {
  Config cfg;
  std::map<std::string, std::string*> strings{
      {"pipeline", &cfg.pipeline}, {"model", &cfg.model},
      {"video", &cfg.video},       {"device", &cfg.device},
      {"render_node", &cfg.render_node}, {"hint", &cfg.hint},
      {"auto_batch", &cfg.auto_batch}};
  std::map<std::string, int*> ints{
      {"width", &cfg.width},     {"height", &cfg.height},
      {"warmup", &cfg.warmup},   {"frames", &cfg.frames},
      {"streams", &cfg.streams}, {"nireq", &cfg.nireq},
      {"queue", &cfg.queue}, {"auto_batch_timeout", &cfg.auto_batch_timeout},
      {"decode_queue", &cfg.decode_queue}};
  std::map<std::string, double*> doubles{
      {"score_threshold", &cfg.score_threshold},
      {"iou_threshold", &cfg.iou_threshold}};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const size_t eq = arg.find('=');
    if (arg.rfind("--", 0) != 0 || eq == std::string::npos) {
      throw std::invalid_argument("expected --key=value, got " + arg);
    }
    const std::string key = arg.substr(2, eq - 2);
    const std::string value = arg.substr(eq + 1);
    if (strings.count(key)) {
      *strings[key] = value;
    } else if (ints.count(key)) {
      *ints[key] = std::stoi(value);
    } else if (doubles.count(key)) {
      *doubles[key] = std::stod(value);
    } else {
      throw std::invalid_argument("unknown option --" + key);
    }
  }
  if (cfg.pipeline != "ocv" && cfg.pipeline != "mpi") {
    throw std::invalid_argument("--pipeline must be ocv or mpi");
  }
  if (cfg.model.empty() || cfg.video.empty()) {
    throw std::invalid_argument("--model and --video are required");
  }
  if (cfg.streams < 1 || cfg.frames < 1 || cfg.warmup < 0 || cfg.queue < 1) {
    throw std::invalid_argument("invalid --streams, --frames, --warmup or --queue");
  }
  return cfg;
}

double Ms(Clock::duration d) {
  return std::chrono::duration<double, std::milli>(d).count();
}

// Process CPU time, user + system, all threads.
double ProcessCpuMs() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  auto ms = [](const timeval& t) { return t.tv_sec * 1e3 + t.tv_usec / 1e3; };
  return ms(usage.ru_utime) + ms(usage.ru_stime);
}

double Percentile(std::vector<double> values, double p) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const size_t index = std::min(
      values.size() - 1, static_cast<size_t>(p / 100.0 * values.size()));
  return values[index];
}

double Mean(const std::vector<double>& values) {
  if (values.empty()) return 0.0;
  double sum = 0;
  for (double v : values) sum += v;
  return sum / values.size();
}

// Measured window: from the moment every stream has finished its warm-up to
// the moment the first stream delivers its last frame, so that all streams
// are active for the whole window.
class Window {
 public:
  explicit Window(int streams) : streams_(streams) {}

  void StreamWarm() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (++warm_ != streams_) return;
    start_ = Clock::now();
    cpu_start_ms_ = ProcessCpuMs();
    started_ = true;
  }

  void StreamEnded() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ended_) return;
    end_ = Clock::now();
    cpu_end_ms_ = ProcessCpuMs();
    ended_ = true;
  }

  bool Valid() const { return started_ && ended_ && end_ > start_; }
  Clock::time_point start() const { return start_; }
  Clock::time_point end() const { return end_; }
  double Seconds() const { return Ms(end_ - start_) / 1e3; }
  double CpuMs() const { return cpu_end_ms_ - cpu_start_ms_; }

 private:
  const int streams_;
  std::mutex mutex_;
  int warm_ = 0;
  bool started_ = false;
  bool ended_ = false;
  Clock::time_point start_;
  Clock::time_point end_;
  double cpu_start_ms_ = 0;
  double cpu_end_ms_ = 0;
};

struct Sample {
  Clock::time_point done;
  double latency_ms;
  int detections;
};

class Stream {
 public:
  void FrameReady(int64_t index) {
    const Clock::time_point now = Clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    ready_[index] = now;
  }

  void FrameDone(int64_t index, int detections) {
    const Clock::time_point now = Clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = ready_.find(index);
    if (it == ready_.end()) return;
    samples_.push_back({now, Ms(now - it->second), detections});
    ready_.erase(it);
  }

  const std::vector<Sample>& samples() const { return samples_; }

 private:
  std::mutex mutex_;
  std::unordered_map<int64_t, Clock::time_point> ready_;
  std::vector<Sample> samples_;
};

// ---------------------------------------------------------------------------
// Post-processing: score filter and class-aware NMS.

int64_t LabelAt(const ov::Tensor& labels, size_t i) {
  if (labels.get_element_type() == ov::element::i64) {
    return labels.data<int64_t>()[i];
  }
  if (labels.get_element_type() == ov::element::i32) {
    return labels.data<int32_t>()[i];
  }
  return static_cast<int64_t>(labels.data<float>()[i]);
}

float Iou(const float* a, const float* b) {
  const float w = std::min(a[2], b[2]) - std::max(a[0], b[0]);
  const float h = std::min(a[3], b[3]) - std::max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const float intersection = w * h;
  const float area_a = (a[2] - a[0]) * (a[3] - a[1]);
  const float area_b = (b[2] - b[0]) * (b[3] - b[1]);
  return intersection / (area_a + area_b - intersection);
}

struct Detection {
  const float* box;  // x1, y1, x2, y2, score
  int64_t label;
};

std::vector<Detection> Detect(const std::vector<ov::Tensor>& outputs,
                              const Config& cfg) {
  const ov::Tensor& boxes = outputs.at(0);
  const ov::Tensor& labels = outputs.at(1);
  const size_t count = boxes.get_shape().at(1);
  const float* data = boxes.data<float>();
  std::vector<Detection> candidates;
  for (size_t i = 0; i < count; ++i) {
    const float* box = data + i * 5;
    if (box[4] >= cfg.score_threshold) {
      candidates.push_back({box, LabelAt(labels, i)});
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const Detection& a, const Detection& b) {
              return a.box[4] > b.box[4];
            });
  std::vector<Detection> kept;
  for (const Detection& candidate : candidates) {
    bool suppressed = false;
    for (const Detection& other : kept) {
      if (other.label == candidate.label &&
          Iou(other.box, candidate.box) > cfg.iou_threshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) kept.push_back(candidate);
  }
  return kept;
}

// ---------------------------------------------------------------------------
// Graphs

mediapipe::CalculatorGraphConfig GraphConfig(const Config& cfg) {
  std::string head = "input_stream: \"tensors\"";
  std::string remote;
  std::string color = "BGR:RGB";
  std::string source;
  std::string input = "TENSORS:tensors";
  if (cfg.Mpi()) {
    head = R"pb(
      input_side_packet: "video_path"
      input_side_packet: "width"
      input_side_packet: "height"
      input_side_packet: "max_frames"
      input_side_packet: "queue_depth"
    )pb";
    remote = absl::StrCat("remote_context: VA va_render_node: \"",
                          cfg.render_node, "\"");
    color = "NV12_2:RGB";
    source = R"pb(
      node {
        calculator: "GstVideoSourceCalculator"
        input_side_packet: "SESSION:session"
        input_side_packet: "VIDEO_PATH:video_path"
        input_side_packet: "WIDTH:width"
        input_side_packet: "HEIGHT:height"
        input_side_packet: "MAX_FRAMES:max_frames"
        input_side_packet: "QUEUE_DEPTH:queue_depth"
        output_stream: "FRAME:frame"
      }
    )pb";
    input = "VIDEO_FRAME:frame";
  }
  const std::string text = absl::StrReplaceAll(
      R"pb(
        $HEAD
        max_queue_size: $QUEUE
        node {
          calculator: "OpenVINOSessionCalculator"
          output_side_packet: "SESSION:session"
          node_options: {
            [type.googleapis.com/mediapipe.OpenVINOSessionCalculatorOptions] {
              model_path: "$MODEL"
              device: "$DEVICE"
              $REMOTE
              shape: "$SHAPE"
              layout: "NHWC:NCHW"
              color_format: "$COLOR"
              precision: "u8:fp32"
              num_infer_requests: $NIREQ
              plugin_config { key: "PERFORMANCE_HINT" value: "$PERF" }
              plugin_config { key: "ALLOW_AUTO_BATCHING" value: "$AUTOBATCH" }
              $BATCH_TIMEOUT
            }
          }
        }
        $SOURCE
        node {
          calculator: "OpenVINOInferenceCalculator"
          input_side_packet: "SESSION:session"
          input_stream: "$INPUT"
          output_stream: "TENSORS:output"
          node_options: {
            [type.googleapis.com/mediapipe.OpenVINOInferenceCalculatorOptions] {
              output_order: "boxes"
              output_order: "labels"
            }
          }
        }
      )pb",
      {{"$HEAD", head},
       {"$QUEUE", std::to_string(cfg.queue)},
       {"$MODEL", cfg.model},
       {"$DEVICE", cfg.device},
       {"$REMOTE", remote},
       {"$SHAPE", absl::StrCat("(1,3,", cfg.height, ",", cfg.width, ")")},
       {"$COLOR", color},
       {"$NIREQ", std::to_string(cfg.Nireq())},
       {"$PERF", cfg.hint},
       {"$AUTOBATCH", cfg.auto_batch},
       {"$BATCH_TIMEOUT",
        cfg.auto_batch_timeout > 0
            ? absl::StrCat("plugin_config { key: \"AUTO_BATCH_TIMEOUT\" "
                           "value: \"", cfg.auto_batch_timeout, "\" }")
            : ""},
       {"$SOURCE", source},
       {"$INPUT", input}});
  return mediapipe::ParseTextProtoOrDie<mediapipe::CalculatorGraphConfig>(text);
}

void Check(const absl::Status& status) {
  if (!status.ok()) throw std::runtime_error(status.ToString());
}

// Decodes and resizes on the CPU and pushes host tensors, like an OVMS client.
void FeedOcv(const Config& cfg, mediapipe::CalculatorGraph& graph,
             Stream& stream) {
  cv::VideoCapture capture(
      cfg.video, cv::CAP_FFMPEG,
      {cv::CAP_PROP_HW_ACCELERATION, cv::VIDEO_ACCELERATION_NONE});
  if (!capture.isOpened()) {
    throw std::runtime_error("OpenCV cannot open " + cfg.video);
  }
  const size_t h = cfg.height;
  const size_t w = cfg.width;
  cv::Mat bgr;
  for (int64_t index = 0; index < cfg.Total(); ++index) {
    if (!capture.read(bgr) || bgr.empty()) break;
    ov::Tensor tensor(ov::element::u8, {1, h, w, 3});
    cv::Mat resized(cfg.height, cfg.width, CV_8UC3, tensor.data());
    cv::resize(bgr, resized, resized.size(), 0, 0, cv::INTER_LINEAR);
    stream.FrameReady(index);
    Check(graph.AddPacketToInputStream(
        "tensors", mediapipe::MakePacket<std::vector<ov::Tensor>>(
                       std::vector<ov::Tensor>{tensor})
                       .At(mediapipe::Timestamp(index))));
  }
}

void Report(const Config& cfg, const Window& window,
            const std::vector<std::unique_ptr<Stream>>& streams) {
  std::vector<double> latency;
  int64_t detections = 0;
  size_t min_frames = SIZE_MAX;
  for (const auto& stream : streams) {
    size_t frames = 0;
    for (const Sample& sample : stream->samples()) {
      if (sample.done <= window.start() || sample.done > window.end()) continue;
      latency.push_back(sample.latency_ms);
      detections += sample.detections;
      ++frames;
    }
    min_frames = std::min(min_frames, frames);
  }
  const double seconds = window.Seconds();
  const double frames = static_cast<double>(latency.size());
  const size_t slash = cfg.model.find_last_of('/');
  std::printf(
      "RESULT pipeline=%s model=%s device=%s hint=%s auto_batch=%s "
      "batch_timeout=%d streams=%d nireq=%d "
      "queue=%d decode_queue=%d frames=%zu window_s=%.2f fps=%.2f "
      "fps_per_stream=%.2f "
      "fps_stream_min=%.2f lat_mean_ms=%.3f lat_p50_ms=%.3f lat_p90_ms=%.3f "
      "lat_p99_ms=%.3f cpu_cores=%.2f cpu_ms_per_frame=%.3f "
      "det_per_frame=%.2f\n",
      cfg.pipeline.c_str(), cfg.model.substr(slash + 1).c_str(),
      cfg.device.c_str(), cfg.hint.c_str(), cfg.auto_batch.c_str(),
      cfg.auto_batch_timeout, cfg.streams, cfg.Nireq(),
      cfg.queue, cfg.decode_queue, latency.size(), seconds, frames / seconds,
      frames / seconds / cfg.streams, min_frames / seconds, Mean(latency),
      Percentile(latency, 50), Percentile(latency, 90),
      Percentile(latency, 99), window.CpuMs() / 1e3 / seconds,
      window.CpuMs() / frames, detections / frames);
  std::fflush(stdout);
}

void Run(const Config& cfg) {
  const mediapipe::CalculatorGraphConfig config = GraphConfig(cfg);
  Window window(cfg.streams);
  std::atomic<bool> first_logged{false};
  std::vector<std::unique_ptr<Stream>> streams;
  std::vector<std::unique_ptr<mediapipe::CalculatorGraph>> graphs;
  for (int i = 0; i < cfg.streams; ++i) {
    streams.push_back(std::make_unique<Stream>());
    Stream* stream = streams.back().get();
    auto graph = std::make_unique<mediapipe::CalculatorGraph>();
    Check(graph->Initialize(config));
    graph->SetGraphInputStreamAddMode(
        mediapipe::CalculatorGraph::GraphInputStreamAddMode::WAIT_TILL_NOT_FULL);
    if (cfg.Mpi()) {
      Check(graph->ObserveOutputStream(
          "frame", [stream](const mediapipe::Packet& packet) {
            stream->FrameReady(packet.Timestamp().Value());
            return absl::OkStatus();
          }));
    }
    Check(graph->ObserveOutputStream(
        "output", [&cfg, &window, &first_logged,
                   stream](const mediapipe::Packet& packet) {
          const int64_t index = packet.Timestamp().Value();
          try {
            const std::vector<Detection> detections =
                Detect(packet.Get<std::vector<ov::Tensor>>(), cfg);
            stream->FrameDone(index, static_cast<int>(detections.size()));
            if (!detections.empty() && !first_logged.exchange(true)) {
              const Detection& best = detections.front();
              std::printf(
                  "INFO first detections=%zu best=(%.0f,%.0f,%.0f,%.0f) "
                  "score=%.2f label=%lld\n",
                  detections.size(), best.box[0], best.box[1], best.box[2],
                  best.box[3], best.box[4],
                  static_cast<long long>(best.label));
            }
          } catch (const std::exception& e) {
            return absl::InternalError(e.what());
          }
          if (index == cfg.warmup) window.StreamWarm();
          if (index == cfg.Total() - 1) window.StreamEnded();
          return absl::OkStatus();
        }));
    graphs.push_back(std::move(graph));
  }

  std::map<std::string, mediapipe::Packet> side_packets;
  if (cfg.Mpi()) {
    side_packets = {
        {"video_path", mediapipe::MakePacket<std::string>(cfg.video)},
        {"width", mediapipe::MakePacket<int>(cfg.width)},
        {"height", mediapipe::MakePacket<int>(cfg.height)},
        {"max_frames", mediapipe::MakePacket<int64_t>(cfg.Total())},
        {"queue_depth", mediapipe::MakePacket<int>(cfg.decode_queue)}};
  }
  for (auto& graph : graphs) Check(graph->StartRun(side_packets));

  std::vector<std::exception_ptr> errors(cfg.streams);
  if (!cfg.Mpi()) {
    std::vector<std::thread> threads;
    for (int i = 0; i < cfg.streams; ++i) {
      threads.emplace_back([&, i] {
        try {
          FeedOcv(cfg, *graphs[i], *streams[i]);
        } catch (...) {
          errors[i] = std::current_exception();
        }
        graphs[i]->CloseInputStream("tensors").IgnoreError();
      });
    }
    for (auto& thread : threads) thread.join();
  }
  for (auto& graph : graphs) Check(graph->WaitUntilDone());
  for (auto& error : errors) {
    if (error) std::rethrow_exception(error);
  }
  if (!window.Valid()) {
    throw std::runtime_error(
        "no measured window: the video has fewer than warmup+frames frames "
        "or the streams did not overlap");
  }
  Report(cfg, window, streams);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Run(ParseArgs(argc, argv));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR %s\n", e.what());
    return 1;
  }
}
