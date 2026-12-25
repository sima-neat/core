#pragma once

// An HTTP server inside a test, on a free port of the loopback: each connection is given to the
// test's function on a thread of its own, once its request is read. Nothing of it waits by time
// alone: a client that goes away and the server's end both wake it.

#include "test_utils.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace sima_test {

class HttpServer {
public:
  class Client {
  public:
    std::string request; ///< its head
    std::size_t number;  ///< of the connections, from 0

    /// False once the client is gone or the server ends.
    bool send(std::string_view bytes) const {
      while (!bytes.empty()) {
        const ssize_t sent = ::send(fd_, bytes.data(), bytes.size(), MSG_NOSIGNAL);
        if (sent <= 0) {
          return false;
        }
        bytes.remove_prefix(static_cast<std::size_t>(sent));
      }
      return true;
    }
    /// Until the client is gone or the server ends.
    void wait() const {
      char bytes[256];
      while (::recv(fd_, bytes, sizeof bytes, 0) > 0) {
      }
    }

  private:
    friend class HttpServer;
    Client(int fd, std::size_t n) : number(n), fd_(fd) {}
    int fd_;
  };

  explicit HttpServer(std::function<void(const Client&)> serve) : serve_(std::move(serve)) {
    listener_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in at{};
    at.sin_family = AF_INET;
    at.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
    socklen_t size = sizeof at;
    require(listener_ >= 0 && ::bind(listener_, reinterpret_cast<sockaddr*>(&at), size) == 0 &&
                ::listen(listener_, 16) == 0 &&
                ::getsockname(listener_, reinterpret_cast<sockaddr*>(&at), &size) == 0,
            "a port for the test's server");
    port_ = ::ntohs(at.sin_port);
    accepts_ = std::thread([this] { accept_all(); });
  }
  ~HttpServer() {
    ::shutdown(listener_, SHUT_RDWR);
    accepts_.join();
    {
      const std::lock_guard<std::mutex> lock(mu_);
      for (const int fd : open_) {
        ::shutdown(fd, SHUT_RDWR);
      }
    }
    for (std::thread& client : clients_) {
      client.join();
    }
    ::close(listener_);
  }
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  std::string url(const std::string& path = "/cam", const std::string& login = {}) const {
    return "http://" + (login.empty() ? "" : login + "@") + "127.0.0.1:" + std::to_string(port_) +
           path;
  }
  /// The head of every request, in their order.
  std::vector<std::string> requests() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return requests_;
  }

private:
  void accept_all() {
    for (std::size_t number = 0;; ++number) {
      const int fd = ::accept4(listener_, nullptr, nullptr, SOCK_CLOEXEC);
      if (fd < 0) {
        return;
      }
      const std::lock_guard<std::mutex> lock(mu_);
      open_.push_back(fd);
      clients_.emplace_back([this, fd, number] { answer(Client(fd, number)); });
    }
  }
  void answer(Client client) {
    char byte = 0;
    while (!client.request.ends_with("\r\n\r\n") && ::recv(client.fd_, &byte, 1, 0) == 1) {
      client.request += byte;
    }
    {
      const std::lock_guard<std::mutex> lock(mu_);
      requests_.push_back(client.request);
    }
    serve_(client);
    ::shutdown(client.fd_, SHUT_WR); // what was sent arrives, and then the end
    client.wait();
    const std::lock_guard<std::mutex> lock(mu_);
    open_.remove(client.fd_);
    ::close(client.fd_);
  }

  const std::function<void(const Client&)> serve_;
  int listener_ = -1;
  std::uint16_t port_ = 0;
  mutable std::mutex mu_;
  std::list<int> open_;
  std::list<std::thread> clients_;
  std::vector<std::string> requests_;
  std::thread accepts_;
};

inline std::string multipart_head(const std::string& boundary = "frame") {
  return "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=" + boundary +
         "\r\nConnection: close\r\n\r\n";
}
inline std::string jpeg_part(std::string_view jpeg, const std::string& boundary = "frame") {
  return "--" + boundary +
         "\r\nContent-Type: image/jpeg\r\nContent-Length: " + std::to_string(jpeg.size()) +
         "\r\n\r\n" + std::string(jpeg) + "\r\n";
}

/// The pictures of a file of JPEGs one after another (tests/assets/video/make_films.py).
inline std::vector<std::string> jpegs_of(const std::string& file) {
  std::vector<std::string> out;
  const std::string start = "\xFF\xD8\xFF";
  for (std::size_t at = file.find(start); at != std::string::npos;) {
    const std::size_t next = file.find(start, at + 1);
    out.push_back(file.substr(at, next - at));
    at = next;
  }
  return out;
}

} // namespace sima_test
