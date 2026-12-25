// The readers of an MP4 or MOV file and of an HTTP camera alone (DataflowMediaReader.h): no
// decoder, no Session, no device.
//
//   films      every access unit once, in decode order, with the file's times and rate, each
//              keyframe with its parameter sets; also from a fragmented file, one with audio and
//              two videos, one that keeps its parameter sets in the stream, and one whose size
//              changes
//   ends       a cut file ends after its last whole picture; a unit larger than the decoder takes
//              fails
//   refusals   what is no H.264 video in an MP4 or MOV file, each with its text
//   damage     a film cut at any place, or with bytes overwritten, ends or is refused
//   stop       ends the reading
//
//
// and of an HTTP camera, a server inside this program:
//
//   http       every JPEG once, whole and as it was sent, its arrival rising, whatever the parts'
//              headers, boundaries and lengths say; what is no whole JPEG is passed over
//   http ends  the server's end, a connection that breaks, silence, a picture of another size
//   http login asked for by Basic and Digest, kept on the same server, never given to another, in
//              no text and no line of libavformat's
//   http build a camera that does not answer, one that comes later, answers that are no stream
//   http bytes a picture without an end, bytes that are no picture, damage: bounded
//   http stop  ends a reader that waits
//
// The films are tests/assets/video (make_films.py).

#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "nodes/io/HttpSource.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/runtime/DataflowMediaReader.h"
#include "asset_utils.h"
#include "support/http_mjpeg_server.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <sys/resource.h>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;
using namespace simaai::neat;
using pipeline_internal::df::MediaRow;
using runtime::DataflowHttpReader;
using runtime::DataflowMediaReader;
using sima_test::HttpServer;
using sima_test::jpeg_part;
using sima_test::multipart_head;
using Read = DataflowMediaReader::Read;

std::string film(const std::string& name) {
  return sima_test::test_shared_asset_path(fs::path("tests/assets/video") / name).string();
}

DataflowMediaReader open(const std::string& path, int track = 0) {
  return DataflowMediaReader(path, track, "FileInput 'film'", "Graph::build");
}

// The time of picture `n` of a film of 30000/1001 pictures a second, the nanoseconds cut off.
std::int64_t time_of(std::int64_t n) {
  return n * 1001 * 1'000'000'000 / 30000;
}

// Reads the film `name` to its end. Every film shows its pictures two frame times after the first
// decode time: B-frames.
void a_film(const std::string& name, std::size_t count, int track = 0) {
  DataflowMediaReader reader = open(film(name), track);
  require(reader.video().fps_num == 30000U && reader.video().fps_den == 1001U,
          name + ": the file's rate");
  std::vector<std::int64_t> shown;
  Read read = reader.next();
  for (; read == Read::Unit; read = reader.next()) {
    const auto& [bytes, row] = reader.unit();
    const std::string which = name + ", unit " + std::to_string(shown.size());
    require(bytes.size() > 4U && bytes[0] == std::byte{0} && bytes[1] == std::byte{0},
            which + ": Annex B");
    require(row.dts == time_of(static_cast<std::int64_t>(shown.size())),
            which + ": its decode time " + std::to_string(row.dts));
    require(row.duration == time_of(1), which + ": its duration " + std::to_string(row.duration));
    const bool key = shown.size() % 24U == 0U;
    require(row.flags == (key ? MediaRow::kKeyframe | MediaRow::kParameterSets : 0U),
            which + ": its flags " + std::to_string(row.flags));
    shown.push_back(row.pts);
  }
  require(read == Read::End && reader.next() == Read::End, name + ": ends, and stays at its end");
  require(shown.size() == count, name + ": " + std::to_string(shown.size()) + " units");
  std::ranges::sort(shown);
  // A cut file has the last pictures' references but not all pictures between them.
  for (std::size_t n = 0; n < (name == "cut.mp4" ? count - 4U : count); ++n) {
    require(shown[n] == time_of(static_cast<std::int64_t>(n) + 2),
            name + ": the time of picture " + std::to_string(n) + ": " + std::to_string(shown[n]));
  }
  std::cout << "[OK] " << name << " track " << track << "\n";
}

void the_facts() {
  const DataflowMediaReader numbers = open(film("numbers.mp4"));
  const auto& d = numbers.video().description;
  require(d.coded_width == 640U && d.coded_height == 368U && d.width == 640U && d.height == 360U,
          "a 640x360 film: coded 640x368");
  DataflowMediaReader changes = open(film("size_change.mp4"));
  for (int n = 0; n < 48; ++n) {
    require(changes.next() == Read::Unit, "size_change.mp4 reads on");
    if (n % 24 == 0) {
      const MediaRow& row = changes.unit().row;
      require(row.coded_width == (n == 0 ? 640 : 320) && row.coded_height == (n == 0 ? 368 : 240),
              "each keyframe states its own size: " + std::to_string(row.coded_width));
    }
  }
}

// The decoder's input holds one unit of a bound that follows from the frame size.
void a_large_unit() {
  DataflowMediaReader reader = open(film("large_unit.mp4"));
  for (int n = 0; n < 8; ++n) {
    require(reader.next() == Read::Unit, "the units in front of the large one");
  }
  require(reader.next() == Read::Failed && reader.next() == Read::Failed, "the large one fails");
  require_contains(reader.failure(), "access unit 8 has ", "which unit it is");
  require_contains(reader.failure(), "bytes, and the decoder takes 12288 for this frame size",
                   "why it fails");
}

void refused(const std::string& path, const char* code, const std::string& fact, int track = 0) {
  require_neat_error([&] { (void)open(path, track); }, code,
                     "Graph::build: node FileInput 'film': " + fact);
  std::cout << "[OK] refused: " << fact << "\n";
}

void write(const std::string& path, const std::string& bytes) {
  std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
}

std::string bytes_of(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

void refusals(const std::string& scratch) {
  namespace codes = error_codes;
  refused("/nonexistent/film.mp4", codes::kFileNotFound, "there is no such file");
  refused("/dev/null", codes::kIoOpen, "it is not a file");
  refused(fs::temp_directory_path().string(), codes::kIoOpen, "it is not a file");
  write(scratch, "");
  refused(scratch, codes::kIoOpen, "it is no MP4 or MOV file, or its index is cut off");
  write(scratch, std::string(100'000, 'x'));
  refused(scratch, codes::kIoOpen, "it is no MP4 or MOV file, or its index is cut off");
  refused(film("h265.mp4"), codes::kMediaFormat,
          "the file's video is hevc, and VideoInputGroup decodes H.264");
  refused(film("ten_bit.mp4"), codes::kMediaFormat,
          "its H.264 video has 10 bits a sample and chroma format 1, and the decoder takes 8-bit "
          "4:2:0 (chroma format 1)");
  for (const int track : {2, -1}) {
    refused(film("audio_two_videos.mp4"), codes::kOptionOutOfRange,
            "the file has 2 video track(s), and track " + std::to_string(track) +
                " is asked, counted from 0",
            track);
  }
}

// Whatever the bytes are, the file is refused or read to an end.
void damage(const std::string& scratch) {
  const std::string files[] = {bytes_of(film("numbers.mp4")), bytes_of(film("fragmented.mp4")),
                               bytes_of(film("cut.mp4")), bytes_of(film("size_change.mp4"))};
  int opened = 0;
  int refusals = 0;
  const auto reads = [&](const std::string& bytes) {
    write(scratch, bytes);
    try {
      DataflowMediaReader reader = open(scratch);
      ++opened;
      std::size_t units = 0;
      while (reader.next() == Read::Unit) {
        ++units;
        require(reader.unit().bytes.size() <= reader.video().description.max_unit_bytes,
                "a unit that the decoder's input holds");
        require(units <= 100'000U, "a damaged file ends");
      }
    } catch (const NeatError& e) {
      ++refusals;
      require(!e.report().error_code.empty(), std::string("a code: ") + e.what());
    }
  };
  std::uint32_t random = 1;
  const auto next_random = [&random] { return random = random * 1664525U + 1013904223U; };
  for (const std::string& whole : files) {
    for (std::size_t size = 0; size < whole.size(); size += 97U) {
      reads(whole.substr(0, size));
    }
    for (int round = 0; round < 150; ++round) {
      std::string bytes = whole;
      for (int n = 0; n < 1 + round % 8; ++n) {
        bytes[(next_random() >> 8U) % bytes.size()] = static_cast<char>(next_random() >> 24U);
      }
      reads(bytes);
    }
  }
  require(opened > 0 && refusals > 0, "some damaged files open, some do not");
  std::cout << "[OK] damage: " << opened << " files read to an end, " << refusals << " refused\n";
}

void stop() {
  DataflowMediaReader reader = open(film("numbers.mp4"));
  require(reader.next() == Read::Unit, "the first unit");
  reader.stop();
  require(reader.next() == Read::Stopped && reader.next() == Read::Stopped, "stopped");
}

// ---- an HTTP camera -------------------------------------------------------------------------

using Client = HttpServer::Client;

// Eight pictures of 320x240.
const std::vector<std::string>& pictures() {
  static const std::vector<std::string> all = [] {
    std::vector<std::string> out = sima_test::jpegs_of(bytes_of(film("numbers.mjpeg")));
    out.resize(8);
    return out;
  }();
  return all;
}

// `jpeg` with the byte `after` its frame header's marker changed.
std::string changed(std::string jpeg, std::size_t after, char value) {
  jpeg.at(jpeg.find("\xFF\xC0") + after) = value;
  return jpeg;
}

DataflowHttpReader camera(const std::string& url, int timeout_seconds = 15, int retries = 0) {
  return DataflowHttpReader(
      {.location = url, .timeout_seconds = timeout_seconds, .retries = retries},
      "HttpSource 'camera'", "Graph::build");
}

// Reads all: every one of `sent`, and then `end`.
void reads(DataflowHttpReader& reader, const std::vector<std::string>& sent, Read end,
           const std::string& row) {
  std::int64_t before = 0;
  std::size_t n = 0;
  Read read = reader.next();
  for (; read == Read::Unit; read = reader.next()) {
    const auto& [bytes, facts] = reader.unit();
    require(n < sent.size() && std::ranges::equal(std::as_bytes(std::span(sent[n])), bytes),
            row + ": picture " + std::to_string(n) + " as it was sent");
    require(facts.pts > before && facts.instant == MediaRow::Instant::Arrival && facts.wall > 0 &&
                facts.codec == MediaRow::Codec::Jpeg && facts.flags == MediaRow::kKeyframe &&
                facts.coded_width == 320U && facts.coded_height == 240U,
            row + ": the facts of picture " + std::to_string(n));
    before = facts.pts;
    ++n;
  }
  require(read == end && reader.next() == end && n == sent.size(),
          row + ": " + std::to_string(n) + " pictures, then " +
              std::to_string(static_cast<int>(read)) + " " + reader.failure());
  std::cout << "[OK] http: " << row << "\n";
}

void http_streams() {
  const auto body = [](const std::string& before, const std::string& behind) {
    std::string out;
    for (const std::string& jpeg : pictures()) {
      out += before + jpeg + behind;
    }
    return out;
  };
  const std::string part = "--frame\r\nContent-Type: image/jpeg\r\n\r\n";
  const std::string head = multipart_head();
  std::string whole;
  std::string chunked;
  for (const std::string& jpeg : pictures()) {
    whole += jpeg_part(jpeg);
    char size[16];
    std::snprintf(size, sizeof size, "%zx\r\n", jpeg_part(jpeg).size());
    chunked += size + jpeg_part(jpeg) + "\r\n";
  }
  // A thumbnail inside an application segment: a JPEG in the JPEG's header.
  std::string thumbnail = pictures()[0];
  thumbnail.insert(2, std::string("\xFF\xE1\x00\x0C", 4) + "\xFF\xD8\xFF\xD9" + "\xFF\xD8\xFF" +
                          "...");
  const std::string cut = pictures()[3].substr(0, 1000);
  struct Row {
    const char* name;
    std::string answer;
    std::vector<std::string> sent = pictures();
  };
  const Row rows[] = {
      {"Content-Length", head + whole},
      {"no Content-Length", head + body(part, "\r\n")},
      {"its end marked", head + whole + "--frame--\r\n"},
      {"chunks", "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace;boundary=frame\r\n"
                 "Transfer-Encoding: chunked\r\n\r\n" +
                     chunked + "0\r\n\r\n"},
      {"a boundary that starts with --",
       multipart_head("--frame") + body("----frame\r\nContent-Type: image/jpeg\r\n\r\n", "\r\n")},
      {"a quoted boundary", multipart_head("\"frame\"") + whole},
      {"another boundary than stated", multipart_head("other") + whole},
      {"no Content-Type of a part", head + body("--frame\r\n\r\n", "\r\n")},
      {"line feeds alone", head + body("--frame\nContent-Type: image/jpeg\n\n", "\n")},
      {"a Content-Length too short",
       head + body("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 10\r\n\r\n", "\r\n")},
      {"a Content-Length of 2 GB",
       head + body("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 2147483647\r\n\r\n",
                   "\r\n")},
      {"a negative Content-Length",
       head + body("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: -1\r\n\r\n", "\r\n")},
      {"padding behind each picture", head + body(part, std::string(300, '\0') + "\r\n")},
      {"parts that are no JPEG", head + jpeg_part("") + jpeg_part("text") +
                                     jpeg_part("\xFF\xD8\xFF, no more") + whole +
                                     jpeg_part(std::string(5000, '\xFF'))},
      {"a part cut off in front of the next", head + part + cut + "\r\n" + whole},
      {"a last picture cut off", head + whole + part + cut},
      {"a JPEG in a header", head + jpeg_part(thumbnail), {thumbnail}},
      {"two pictures in a part",
       head + part + pictures()[0] + pictures()[1] + "\r\n",
       {pictures()[0], pictures()[1]}},
  };
  for (const Row& row : rows) {
    HttpServer server([&row](const Client& client) { (void)client.send(row.answer); });
    DataflowHttpReader reader = camera(server.url());
    const auto& d = reader.video().description;
    require(d.width == 320U && d.height == 240U && d.chroma_format == 1U, "320x240, 4:2:0");
    reads(reader, row.sent, Read::End, row.name);
  }
  // Byte by byte: every place where a read can end.
  HttpServer slow([&](const Client& client) {
    (void)client.send(head);
    for (const char byte : jpeg_part(pictures()[0]) + jpeg_part(pictures()[1])) {
      (void)client.send({&byte, 1});
      if (static_cast<unsigned char>(byte) >= 0xC0U) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }
  });
  DataflowHttpReader bytes = camera(slow.url());
  reads(bytes, {pictures()[0], pictures()[1]}, Read::End, "byte by byte");
  const std::string jpeg422 = sima_test::jpegs_of(bytes_of(film("numbers_422.mjpeg"))).at(0);
  HttpServer other([&](const Client& client) { (void)client.send(head + jpeg_part(jpeg422)); });
  DataflowHttpReader reader = camera(other.url());
  require(reader.video().description.chroma_format == 2U, "a 4:2:2 camera");
}

void http_ends() {
  const auto fails = [](const std::string& row, const std::string& answer, std::size_t whole,
                        const std::string& why, bool stays) {
    HttpServer server([&](const Client& client) {
      if (client.send(answer) && stays) {
        client.wait();
      }
    });
    DataflowHttpReader reader = camera(server.url(), 1);
    reads(reader, {pictures().begin(), pictures().begin() + static_cast<std::ptrdiff_t>(whole)},
          Read::Failed, row);
    require_contains(reader.failure(), why, row);
    require(server.requests().size() == 1U, row + ": one connection");
  };
  const std::string two = jpeg_part(pictures()[0]) + jpeg_part(pictures()[1]);
  fails("silent", multipart_head() + two, 2, "it sent nothing for 1 s (timeout_seconds)", true);
  std::string sized = multipart_head() + two;
  sized.insert(sized.find("\r\n") + 2, "Content-Length: 1000000\r\n");
  fails("a connection that breaks", sized, 2, "its connection was lost (", false);
  fails("another size", multipart_head() + two + jpeg_part(changed(pictures()[2], 6, '\x78')), 2,
        "its pictures changed from 320x240 4:2:0 to 320x120 4:2:0; build the Graph again", true);
  fails("another chroma", multipart_head() + two + jpeg_part(changed(pictures()[2], 11, '\x21')), 2,
        "its pictures changed from 320x240 4:2:0 to 320x240 4:2:2; build the Graph again", true);
  fails("a progressive picture",
        multipart_head() + two + jpeg_part(changed(pictures()[2], 1, '\xC2')), 2,
        "the decoder does not take its JPEGs: set the camera to baseline JPEG", true);
}

void http_refused(const std::string& row, const std::string& url, const char* code,
                  const std::string& fact, int timeout_seconds = 15, int retries = 0) {
  try {
    (void)camera(url, timeout_seconds, retries);
  } catch (const NeatError& e) {
    const std::string text = e.what() + e.report().to_json();
    require(e.report().error_code == code &&
                text.find("Graph::build: node HttpSource 'camera': " + fact) != std::string::npos,
            row + ": " + text);
    require(text.find("eve") == std::string::npos && text.find("apple") == std::string::npos,
            row + ": a login in " + text);
    std::cout << "[OK] http refused: " << row << "\n";
    return;
  }
  require(false, row + ": opened");
}

// Basic: "eve:apple"; Digest: the user's name, and an answer computed from the password.
void http_login() {
  const std::string basic = "Authorization: Basic ZXZlOmFwcGxl\r\n";
  const std::string stream = multipart_head() + jpeg_part(pictures()[0]);
  const auto asks = [](const std::string& how) {
    return "HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: " + how +
           "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
  };
  const auto moved = [](const std::string& to) {
    return "HTTP/1.1 302 Found\r\nLocation: " + to +
           "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
  };
  const auto has = [](const std::string& request, const std::string& text) {
    return request.find(text) != std::string::npos;
  };
  // Another server that asks for a login: it gets none.
  HttpServer stranger([&](const Client& client) {
    (void)client.send(has(client.request, "Authorization") ? stream
                                                           : asks("Basic realm=\"other\""));
  });
  const std::string there = stranger.url("/other").substr(5); // "//127.0.0.1:<port>/other"
  HttpServer server([&](const Client& client) {
    const std::string& request = client.request;
    if (has(request, "GET /digest")) {
      (void)client.send(has(request, "Authorization: Digest username=\"eve\"")
                            ? stream
                            : asks("Digest realm=\"cam\", nonce=\"1\", qop=\"auth\""));
    } else if (!has(request, basic)) {
      (void)client.send(asks("Basic realm=\"cam\""));
    } else if (has(request, "GET /near")) {
      (void)client.send(moved("/cam"));
    } else if (has(request, "GET /far")) {
      (void)client.send(moved("http:" + there));
    } else if (has(request, "GET /beside")) {
      (void)client.send(moved(there));
    } else {
      (void)client.send(stream);
    }
  });
  for (const char* const path : {"/cam", "/digest", "/near"}) {
    DataflowHttpReader reader = camera(server.url(path, "eve:apple"));
    reads(reader, {pictures()[0]}, Read::End, std::string("login ") + path);
  }
  const std::string no = "it cannot be read (Server returned 401 Unauthorized";
  http_refused("no login", server.url("/cam"), error_codes::kIoOpen, no);
  http_refused("a wrong login", server.url("/cam", "eve:apples"), error_codes::kIoOpen, no);
  const std::size_t before = stranger.requests().size();
  http_refused("sent to another server", server.url("/far", "eve:apple"), error_codes::kIoOpen, no);
  http_refused("sent to another server, no scheme", server.url("/beside", "eve:apple"),
               error_codes::kIoOpen, no);
  const std::vector<std::string> strange = stranger.requests();
  require(strange.size() >= before + 2U, "both were followed: " + std::to_string(strange.size()));
  for (const std::string& request : strange) {
    require(!has(request, "Authorization") && !has(request, "eve") && !has(request, "apple"),
            "the other server got a login: " + request);
  }
}

void http_build() {
  namespace codes = error_codes;
  const auto status = [](const std::string& line) {
    return "HTTP/1.1 " + line + "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
  };
  const auto answers = [](const std::string& row, const std::string& answer, const char* code,
                          const std::string& fact) {
    HttpServer server([&](const Client& client) { (void)client.send(answer); });
    http_refused(row, server.url(), code, fact, 15, 3);
    require(server.requests().size() == 1U, row + ": an answer is final");
  };
  answers("404", status("404 Not Found"), codes::kIoOpen,
          "it cannot be read (Server returned 404 Not Found)");
  answers("503", status("503 Busy"), codes::kIoOpen, "it cannot be read (Server returned 5XX");
  answers("a page", "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n<html>login</html>",
          codes::kMediaFormat, "its answer is no multipart stream (multipart/x-mixed-replace)");
  answers("one picture", "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\n\r\n" + pictures()[0],
          codes::kMediaFormat, "its answer is no multipart stream (multipart/x-mixed-replace)");
  answers("an end without a picture", multipart_head() + jpeg_part("text"), codes::kMediaFormat,
          "its stream ended without a JPEG picture");
  answers("nothing at all", multipart_head(), codes::kMediaFormat,
          "its stream ended without a JPEG picture");
  answers("progressive", multipart_head() + jpeg_part(changed(pictures()[0], 1, '\xC2')),
          codes::kMediaFormat, "the decoder does not take its JPEGs");
  answers("4:4:4", multipart_head() + jpeg_part(changed(pictures()[0], 11, '\x11')),
          codes::kMediaFormat, "the decoder does not take its JPEGs");
  std::string nowhere;
  {
    HttpServer gone([](const Client&) {});
    nowhere = gone.url();
  }
  http_refused("no server", nowhere, codes::kIoOpen, "it does not answer (Connection refused)", 15,
               1);
  {
    HttpServer server([](const Client& client) { client.wait(); });
    http_refused("no answer", server.url(), codes::kIoOpen,
                 "it sent nothing for 1 s (timeout_seconds)", 1, 1);
    require(server.requests().size() == 2U, "asked once more");
  }
  // It answers, sends headers only, and gives pictures from the third time on.
  HttpServer late([](const Client& client) {
    if (client.number == 1U) {
      (void)client.send(multipart_head());
    }
    if (client.number < 2U) {
      client.wait();
    } else {
      (void)client.send(multipart_head() + jpeg_part(pictures()[0]));
    }
  });
  DataflowHttpReader reader = camera(late.url(), 1, -1);
  reads(reader, {pictures()[0]}, Read::End, "a camera that comes later");
  require(late.requests().size() == 3U, "the third request");
}

void http_bytes() {
  const auto endless = [](const std::string& first, const std::string& start) {
    return [first, start](const Client& client) {
      const std::string more(100'000, '\x55');
      for (bool on = client.send(multipart_head() + first + start); on;) {
        on = client.send(more);
      }
    };
  };
  const std::string start = pictures()[1].substr(0, pictures()[1].size() - 2U); // no EOI
  {
    HttpServer server(endless("", "--frame\r\n\r\n" + start));
    http_refused("a picture without an end", server.url(), error_codes::kMediaFormat,
                 "one of its pictures has more than the 14155776 bytes that the decoder takes");
  }
  {
    HttpServer server(endless(jpeg_part(pictures()[0]), "--frame\r\n\r\n" + start));
    DataflowHttpReader reader = camera(server.url());
    reads(reader, {pictures()[0]}, Read::Failed, "a later picture without an end");
    require_contains(reader.failure(), "more than the 118784 bytes", "the bound of 320x240");
  }
  // 128 MB that are no picture, between two that are.
  HttpServer server([](const Client& client) {
    (void)client.send(multipart_head() + jpeg_part(pictures()[0]));
    const std::string junk(1 << 20, '\xD8');
    for (int n = 0; n < 128; ++n) {
      (void)client.send(junk);
    }
    (void)client.send(jpeg_part(pictures()[1]));
  });
  const auto memory = [] {
    rusage usage{};
    ::getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss; // KB
  };
  const long before = memory();
  DataflowHttpReader reader = camera(server.url());
  reads(reader, {pictures()[0], pictures()[1]}, Read::End, "128 MB that are no picture");
  require(memory() - before < 64 * 1024, "they are not kept");

  // Whatever the bytes are, the stream is refused or read to an end.
  std::string whole = multipart_head();
  const std::size_t head = whole.size();
  for (const std::string& jpeg : pictures()) {
    whole += jpeg_part(jpeg);
  }
  std::uint32_t random = 1;
  const auto next_random = [&random] { return random = random * 1664525U + 1013904223U; };
  int refused = 0;
  int read = 0;
  for (int round = 0; round < 200; ++round) {
    std::string bytes = whole;
    for (int n = 0; n < 1 + round % 40; ++n) {
      bytes[head + (next_random() >> 8U) % (bytes.size() - head)] =
          static_cast<char>(next_random() >> 24U);
    }
    HttpServer damaged([&bytes](const Client& client) { (void)client.send(bytes); });
    try {
      DataflowHttpReader damage = camera(damaged.url());
      std::size_t units = 0;
      while (damage.next() == Read::Unit) {
        require(damage.unit().bytes.size() <= damage.video().description.max_unit_bytes &&
                    ++units <= 100U,
                "units that the decoder takes, and an end");
      }
      ++read;
    } catch (const NeatError& e) {
      require(!e.report().error_code.empty(), std::string("a code: ") + e.what());
      ++refused;
    }
  }
  std::cout << "[OK] http damage: " << read << " streams read to an end, " << refused
            << " refused\n";
}

void http_stop() {
  HttpServer server([](const Client& client) {
    (void)client.send(multipart_head() + jpeg_part(pictures()[0]) + "--frame\r\n");
    client.wait();
  });
  DataflowHttpReader reader = camera(server.url(), 0); // no timeout
  require(reader.next() == Read::Unit, "the first picture");
  std::thread stops([&reader] {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    reader.stop();
  });
  const Read read = reader.next();
  stops.join();
  require(read == Read::Stopped && reader.next() == Read::Stopped, "stopped while it waits");
  std::cout << "[OK] http stop\n";
}

} // namespace

int main() {
  return sima_test::run_test("unit_dataflow_media_reader_test", [] {
    for (const char* name : {"numbers.mp4", "fragmented.mp4"}) {
      a_film(name, 60);
    }
    a_film("audio_two_videos.mp4", 60, 0);
    a_film("audio_two_videos.mp4", 60, 1);
    a_film("cut.mp4", 38);
    a_film("sets_in_band.mp4", 24);
    a_film("size_change.mp4", 48);
    the_facts();
    a_large_unit();
    const std::string scratch =
        (sima_test::test_tmp_root() / ("reader_" + std::to_string(::getpid()) + ".mp4")).string();
    fs::create_directories(sima_test::test_tmp_root());
    refusals(scratch);
    damage(scratch);
    fs::remove(scratch);
    stop();
    // A proxy of the machine's is not asked for a server inside this program.
    ::unsetenv("http_proxy");
    http_streams();
    http_ends();
    // Its lines on stderr too, libavformat's among them, name no login.
    std::fflush(stderr);
    const int shown = ::dup(STDERR_FILENO);
    require(std::freopen(scratch.c_str(), "w", stderr) != nullptr, "stderr into a file");
    std::string failure;
    try {
      http_login();
    } catch (const std::exception& e) {
      failure = e.what();
    }
    std::fflush(stderr);
    ::dup2(shown, STDERR_FILENO);
    ::close(shown);
    const std::string lines = bytes_of(scratch);
    std::cerr << lines;
    require(failure.empty(), failure);
    require(lines.find("401") != std::string::npos && lines.find("eve") == std::string::npos &&
                lines.find("apple") == std::string::npos,
            "the lines on stderr");
    fs::remove(scratch);
    http_build();
    http_bytes();
    http_stop();
  });
}
