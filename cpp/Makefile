CXX = g++
CXXFLAGS = -std=c++17 -O3 -Wall
OPENCV_FLAGS = $(shell pkg-config --cflags --libs opencv4 2>/dev/null || pkg-config --cflags --libs opencv)

TARGET = trajectory_visualizer
SOURCE = trajectory_visualizer.cpp

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CXX) $(CXXFLAGS) $(SOURCE) $(OPENCV_FLAGS) -o $(TARGET)

clean:
	rm -f $(TARGET)

install_deps:
	@echo "Installing OpenCV dependencies..."
	@echo "On Ubuntu/Debian: sudo apt-get install libopencv-dev"
	@echo "On CentOS/RHEL: sudo yum install opencv-devel"
	@echo "On macOS: brew install opencv"

.PHONY: all clean install_deps