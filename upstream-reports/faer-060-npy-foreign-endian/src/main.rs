//! `Npy::to_mat` ignores the byte order in the dtype.

use faer::io::npy::Npy;

fn npy_file(byte_order: char, payload: [u8; 8]) -> Vec<u8> {
	let mut header = format!(
		"{{'descr': '{byte_order}f8', 'fortran_order': False, 'shape': (1, 1), }}"
	);
	while (10 + header.len() + 1) % 64 != 0 {
		header.push(' ');
	}
	header.push('\n');
	let mut file = b"\x93NUMPY\x01\x00".to_vec();
	file.extend((header.len() as u16).to_le_bytes());
	file.extend(header.as_bytes());
	file.extend(payload);
	file
}

fn main() {
	let mut wrong = false;
	for (name, order, payload) in [
		("little endian", '<', 1.5f64.to_le_bytes()),
		("big endian", '>', 1.5f64.to_be_bytes()),
	] {
		let file = npy_file(order, payload);
		// 8-byte aligned storage, so that alignment plays no part here
		let mut storage = vec![0u64; file.len().div_ceil(8)];
		for (word, chunk) in storage.iter_mut().zip(file.chunks(8)) {
			let mut w = [0u8; 8];
			w[..chunk.len()].copy_from_slice(chunk);
			*word = u64::from_ne_bytes(w);
		}
		let bytes = unsafe {
			std::slice::from_raw_parts(
				storage.as_ptr() as *const u8,
				file.len(),
			)
		};
		let npy = Npy::new(bytes).unwrap();
		let value = npy.to_mat::<f64>()[(0, 0)];
		println!(
			"{name:<14} dtype {:?}: expected 1.5  actual {value:e}",
			npy.dtype()
		);
		wrong |= value != 1.5;
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}
