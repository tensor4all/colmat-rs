//! `Npy::to_mat` copies, but panics when the source bytes are not aligned.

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
	let file = npy_file('<', 1.5f64.to_le_bytes());
	let mut wrong = false;
	for offset in [0usize, 1] {
		let mut storage = vec![0u64; file.len() / 8 + 2];
		let bytes = unsafe {
			std::slice::from_raw_parts_mut(
				storage.as_mut_ptr() as *mut u8,
				file.len() + 8,
			)
		};
		bytes[offset..offset + file.len()].copy_from_slice(&file);
		let source = &bytes[offset..offset + file.len()];
		let value = std::panic::catch_unwind(|| {
			Npy::new(source).unwrap().to_mat::<f64>()[(0, 0)]
		});
		println!(
			"offset {offset}: expected 1.5  actual {:?}",
			value.as_ref().map_err(|_| "PANIC")
		);
		wrong |= !matches!(value, Ok(v) if v == 1.5);
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}
